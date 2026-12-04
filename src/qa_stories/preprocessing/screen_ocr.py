"""Shared-screen events from the video, with local OCR (RF-04, RF-05).

Implements the two existing interfaces without a paid vision model:

- ``SceneChangeExtractor`` (``FrameExtractor``): saves one PNG each time the
  shared screen changes and then settles.
- ``OcrDescriber`` (``FrameDescriber``): reads the text of that PNG and turns
  it into a ``ScreenEvent`` with the story IDs it can see.

Decisions:

- **Only the shared-screen area** (left 75% of a Meet recording) is analysed;
  the speaker tile on the right belongs to ``speakers.py``.
- **A frame is kept when the screen changed and then stayed still** (two
  samples in a row look alike), **or every few seconds while it keeps moving**
  (``pick_scenes``). Only waiting for it to settle lost whole stretches: on a
  real meeting a work item was scrolled slowly for 42 s (criteria 12 to 18)
  and no frame was kept, because the screen never stood still.
- **Change is measured by rows, not only by pixels.** A page of thin dark text
  on white, scrolled, changes 3-6 % of the pixels of a small grayscale sample:
  it looked like noise. The share of rows that changed tells them apart: 2-5 %
  for a still screen (cursor, compression), 26-37 % for a scroll or new content.
- **Story IDs are read from the text**: Azure DevOps ("User Story 172301",
  "#172301") and the HU format ("HU-20"). They are stored canonical:
  ``172301`` and ``HU-20``. Work items of other kinds (incidents, PRs) are
  not stories and are ignored.
- **The description is what the screen shows, one line per row, minus the
  interface around it.** It used to keep only the top lines and the lines
  with a story ID; on a real meeting that left out the acceptance criteria and
  the endpoint list that were on screen, so the QA agent answered that they
  were never shown. Now every content row is kept, and what is dropped is
  interface: the browser tab strip, taskbar clock/weather/date, rows of icons
  with no word, and (meeting-wide, ``drop_recurring_lines``) rows that repeat
  on a large share of the screens, such as the bookmarks bar.
- **Secrets are still hidden.** Shared screens show passwords in URLs,
  internal hosts, chats, and this text is sent to the model provider with the
  timeline. Values after words like ``pwd``/``password``/``token``/``key`` and
  e-mail addresses are masked, and the length is capped at a row boundary.
- **No text-angle classifier.** RapidOCR's classifier flipped some long rows
  (a bold path followed by a plain description) by 180° and they came out as
  noise; a shared screen is never upside down, so the step is skipped.
- Everything runs locally; frames stay in the meeting folder under ``data/``,
  which git ignores (RNF-08).
"""

import logging
import re
import subprocess
from collections.abc import Iterator, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from qa_stories.domain.models import (
    ScreenEvent,
    find_story_ids,
    seconds_to_time,
    time_to_seconds,
)
from qa_stories.preprocessing.frames import ExtractedFrame, FrameExtractor
from qa_stories.preprocessing.speakers import Gray, OcrModel, video_size
from qa_stories.preprocessing.vision import FrameDescriber

if TYPE_CHECKING:
    from rapidocr_onnxruntime import RapidOCR

log = logging.getLogger(__name__)

# Shared-screen area of a Meet recording, as fractions of the frame.
SCREEN_REGION = (0.0, 0.0, 0.75, 1.0)
SAMPLE_EVERY_S = 2
SAMPLE_WIDTH = 320
PIXEL_DELTA = 30
# Share of pixels that must move for "the screen changed" / "it is still".
CHANGED_SHARE = 0.06
STILL_SHARE = 0.02
# Rows: share of the screen's rows (letterbox excluded) where something changed.
# Measured on a real meeting: still 0.02-0.05, scroll or new content 0.26-0.37.
NEW_ROWS = 0.25
QUIET_ROWS = 0.10
ROW_PIXELS = 3
MIN_GAP_S = 6
# While the screen keeps moving, at most one frame every this many seconds.
MOVING_GAP_S = 8
MAX_FRAMES = 400
FRAMES_DIR = "frames"

MIN_CONFIDENCE = 0.6
# A full screen of acceptance criteria measured ~1900 characters.
MAX_DESCRIPTION = 2500
EMPTY_SCREEN = "Pantalla sin texto legible"
LINE_SEPARATOR = "\n"

# A row is interface, not content, when it shows up on at least this share of
# the meeting's screens (and on enough of them: in a short meeting, a row on
# every screen may well be the content being discussed).
RECURRING_SHARE = 0.25
RECURRING_MIN_SCREENS = 8
# Two OCR readings of the same row differ by a few characters.
SAME_ROW_SIMILARITY = 0.85
# Normalized length under which rows with different numbers are never the same row.
DIGITS_MATTER_BELOW = 40

# Bump when the reading rules change, so ``screens.json`` is read again
# without forcing a new transcription (see ``pipeline._screen_events``).
READER_VERSION = 4

_SECRET = re.compile(
    r"(?i)\b(pwd|pass(?:word)?|contrase(?:ñ|n)a|token|secret|api[_-]?key|key|clave)"
    r"(\s*[:=]\s*|\s+)([^\s&\"',;]{3,})"
)


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*")
# Browser tab strips: several tab titles, each ending in a close mark.
_TAB_CLOSE = re.compile(r"[×✕]")


def redact(text: str) -> str:
    """Masks secret-looking values and e-mail addresses."""
    text = _SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}***", text)
    return _EMAIL.sub("***@***", text)


def _is_tab_strip(line: str) -> bool:
    return len(_TAB_CLOSE.findall(line)) >= 2


# Taskbar corner: clock, date, weather ("25°C POR 13:40", "Pred. nublado 02/12/2026").
_TASKBAR = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b|°[CF]\b")
TASKBAR_MAX_WORDS = 5
_WORD = re.compile(r"[^\W\d_]{3,}")


def is_interface(line: str) -> bool:
    """Rows that belong to the window around the content, not to the content."""
    if _is_tab_strip(line):
        return True
    if _TASKBAR.search(line) and len(line.split()) <= TASKBAR_MAX_WORDS:
        return True
    # Editor toolbars and icon rows read as loose letters ("B I U A a AA </> @ #").
    return not _WORD.search(line)


def cap_lines(lines: Sequence[str], limit: int = MAX_DESCRIPTION) -> str:
    """Joins rows up to ``limit`` characters, cutting between rows."""
    kept: list[str] = []
    size = 0
    for line in lines:
        size += len(line) + (len(LINE_SEPARATOR) if kept else 0)
        if size > limit:
            if not kept:  # a single row longer than the limit
                kept.append(line[:limit])
            break
        kept.append(line)
    return LINE_SEPARATOR.join(kept)


def describe_lines(lines: list[str]) -> str:
    """Content rows of a screen, in reading order, redacted and capped.

    The tab strip is dropped (it may hold an e-mail); story IDs in it still
    count, because ``visible_ids`` are read from the whole text.
    """
    content = (redact(line.strip()) for line in lines if line.strip())
    kept = [line for line in content if not is_interface(line)]
    return cap_lines(list(dict.fromkeys(kept)))


# --- Extractor ---------------------------------------------------------------------


def _region(width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = SCREEN_REGION
    return int(width * x), int(height * y), int(width * w), int(height * h)


def _samples(video: Path) -> Iterator[tuple[float, Gray]]:
    """Small grayscale samples of the shared screen, one every ``SAMPLE_EVERY_S``."""
    x, y, w, h = _region(*video_size(video))
    out_h = max(2, round(h * SAMPLE_WIDTH / w / 2) * 2)
    command = [
        "ffmpeg", "-v", "error", "-i", str(video),
        "-vf",
        f"fps=1/{SAMPLE_EVERY_S},crop={w}:{h}:{x}:{y},scale={SAMPLE_WIDTH}:{out_h},format=gray",
        "-f", "rawvideo", "-",
    ]  # fmt: skip
    size = SAMPLE_WIDTH * out_h
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout is not None
        index = 0
        while chunk := process.stdout.read(size):
            if len(chunk) < size:
                break
            yield (
                index * SAMPLE_EVERY_S,
                np.frombuffer(chunk, np.uint8).reshape(out_h, SAMPLE_WIDTH),
            )
            index += 1


def _share(a: Gray, b: Gray) -> float:
    return (
        float(np.count_nonzero(np.abs(a.astype(np.int16) - b.astype(np.int16)) > PIXEL_DELTA))
        / a.size
    )


def rows_changed(a: Gray, b: Gray) -> float:
    """Share of the screen's rows where at least ``ROW_PIXELS`` pixels changed.

    Black letterbox rows (above and below a 16:9 picture in a 4:3 crop) never
    count: they would dilute every change.
    """
    moved = np.abs(a.astype(np.int16) - b.astype(np.int16)) > PIXEL_DELTA
    live = (a > 12).any(axis=1) | (b > 12).any(axis=1)
    changed = (moved.sum(axis=1) >= ROW_PIXELS) & live
    return float(changed.sum()) / max(1, int(live.sum()))


def pick_scenes(samples: Iterator[tuple[float, Gray]]) -> list[float]:
    """Seconds of the frames worth keeping.

    1. **Settled**: two samples in a row look alike and differ from the last kept
       frame. Its time is the first of the two, when the screen appeared, so
       citations point to that moment.
    2. **Moving**: the screen keeps changing (a slow scroll) and its content is
       already far from the last kept frame. Kept at most every ``MOVING_GAP_S``,
       so a scrolled document leaves overlapping frames instead of none.
    """
    kept: list[float] = []
    last_kept: Gray | None = None
    previous: tuple[float, Gray] | None = None
    for second, image in samples:
        if previous is None or last_kept is None:
            kept.append(second)
            last_kept = image
        else:
            appeared, before = previous
            settled = (
                _share(image, before) <= STILL_SHARE and rows_changed(image, before) <= QUIET_ROWS
            )
            if settled:
                is_new = (
                    _share(before, last_kept) > CHANGED_SHARE
                    or rows_changed(before, last_kept) >= NEW_ROWS
                )
                if is_new and appeared - kept[-1] >= MIN_GAP_S:
                    kept.append(appeared)
                    last_kept = before
            elif second - kept[-1] >= MOVING_GAP_S and rows_changed(image, last_kept) >= NEW_ROWS:
                kept.append(second)
                last_kept = image
            if len(kept) >= MAX_FRAMES:
                log.warning("demasiados cambios de pantalla; se guardan los primeros")
                break
        previous = (second, image)
    return kept


class SceneChangeExtractor(FrameExtractor):
    """One PNG per settled screen change, saved in ``<meeting>/frames/``."""

    def extract(self, video: Path, meeting_folder: Path) -> list[ExtractedFrame]:
        seconds = pick_scenes(_samples(video))
        folder = meeting_folder / FRAMES_DIR
        folder.mkdir(parents=True, exist_ok=True)
        x, y, w, h = _region(*video_size(video))
        frames = []
        for second in seconds:
            t = seconds_to_time(int(second))
            relative = f"{FRAMES_DIR}/{t.replace(':', '')}.png"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y", "-ss", f"{second:.3f}", "-i", str(video),
                    "-frames:v", "1", "-vf", f"crop={w}:{h}:{x}:{y}",
                    str(meeting_folder / relative),
                ],
                check=True,
            )  # fmt: skip
            frames.append(ExtractedFrame(t=t, frame=relative))
        log.info("pantallas extraídas", extra={"frames": len(frames)})
        return frames


# --- Describer ---------------------------------------------------------------------


def group_rows(result: Sequence[Any]) -> list[str]:
    """RapidOCR boxes (``[corners, text, score]``) as rows, top to bottom.

    A box joins a row when its vertical centre is within half a text height of
    the row's. Rounding ``y`` to a fixed grid (the old rule) split boxes that
    sat on a grid edge: a "POST" badge drawn a few pixels lower than its path
    ended up on its own row.
    """
    boxes = []
    for corners, text, score in result:
        if float(score) < MIN_CONFIDENCE:
            continue
        top = min(float(p[1]) for p in corners)
        bottom = max(float(p[1]) for p in corners)
        boxes.append(((top + bottom) / 2, bottom - top, float(corners[0][0]), str(text)))
    boxes.sort(key=lambda b: b[0])

    rows: list[list[tuple[float, float, float, str]]] = []
    for box in boxes:
        if rows:
            row = rows[-1]
            centre = sum(b[0] for b in row) / len(row)
            height = min(box[1], min(b[1] for b in row))
            if abs(box[0] - centre) <= height / 2:
                row.append(box)
                continue
        rows.append([box])
    return [" ".join(b[3] for b in sorted(row, key=lambda b: b[2])) for row in rows]


class OcrDescriber(FrameDescriber):
    """Reads a frame's text with RapidOCR. The model loads on first use."""

    def __init__(self, model: OcrModel) -> None:
        self._model = model
        self._ocr: RapidOCR | None = None

    def lines(self, image_path: Path) -> list[str]:
        if self._ocr is None:
            self._ocr = self._model.load()
        result: Any
        # use_cls=False: see "No text-angle classifier" in the module docstring.
        result, _ = self._ocr(str(image_path), use_cls=False)
        return group_rows(result or [])

    def describe(self, frame: ExtractedFrame, meeting_folder: Path) -> ScreenEvent:
        lines = self.lines(meeting_folder / frame.frame)
        text = " ".join(lines)
        return ScreenEvent(
            t=frame.t,
            frame=frame.frame,
            description=describe_lines(lines) or EMPTY_SCREEN,
            visible_ids=find_story_ids(text),
        )

    def finish(self, events: list[ScreenEvent]) -> list[ScreenEvent]:
        return drop_recurring_lines(events)


def screen_events(
    video: Path, meeting_folder: Path, extractor: FrameExtractor, describer: FrameDescriber
) -> list[ScreenEvent]:
    return describe_frames(extractor.extract(video, meeting_folder), meeting_folder, describer)


def describe_frames(
    frames: list[ExtractedFrame], meeting_folder: Path, describer: FrameDescriber
) -> list[ScreenEvent]:
    """Describes already extracted frames: also used to read them again with another reader."""
    events = describer.describe_many(frames, meeting_folder)
    events.sort(key=lambda e: time_to_seconds(e.t))
    return describer.finish(drop_truncated_ids(events))


def _row_key(line: str) -> str:
    return re.sub(r"[\W_]+", "", line.lower())


def _same_row(a: str, b: str) -> bool:
    if a == b:
        return True
    # In a short row a different number is most of the difference: "Criterio 1"
    # and "Criterio 2" are different rows. In a long one, a stray digit is OCR
    # noise (an icon in the bookmarks bar read as "8").
    short = min(len(a), len(b)) < DIGITS_MATTER_BELOW
    if short and re.sub(r"\D", "", a) != re.sub(r"\D", "", b):
        return False
    # Upper bound of the similarity from the lengths alone: most pairs stop here.
    if not a or not b or 2 * min(len(a), len(b)) / (len(a) + len(b)) < SAME_ROW_SIMILARITY:
        return False
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    return matcher.quick_ratio() >= SAME_ROW_SIMILARITY and matcher.ratio() >= SAME_ROW_SIMILARITY


def drop_recurring_lines(events: list[ScreenEvent]) -> list[ScreenEvent]:
    """Removes rows that repeat across many screens: interface, not content.

    The bookmarks bar, an app's menu, a page header: they appear on most
    screens of a meeting, read slightly differently each time, and push the
    content out of the capped description. A row with a story ID is always
    kept, because it is evidence of which story is on screen.
    """
    needed = max(RECURRING_MIN_SCREENS, RECURRING_SHARE * len(events))
    if len(events) < needed:
        return events

    groups: list[str] = []  # one representative key per distinct row
    screens: list[set[int]] = []  # screens where each group appears
    rows_by_event: list[list[tuple[str, int]]] = []
    for index, event in enumerate(events):
        rows = []
        for line in event.description.split(LINE_SEPARATOR):
            key = _row_key(line)
            group = next((g for g, rep in enumerate(groups) if _same_row(rep, key)), None)
            if group is None:
                group = len(groups)
                groups.append(key)
                screens.append(set())
            screens[group].add(index)
            rows.append((line, group))
        rows_by_event.append(rows)

    recurring = {g for g, seen in enumerate(screens) if len(seen) >= needed}
    if not recurring:
        return events
    log.info("filas repetidas en muchas pantallas descartadas", extra={"rows": len(recurring)})
    cleaned = []
    for event, rows in zip(events, rows_by_event, strict=True):
        kept = [line for line, g in rows if g not in recurring or find_story_ids(line)]
        description = LINE_SEPARATOR.join(kept) or EMPTY_SCREEN
        cleaned.append(event.model_copy(update={"description": description}))
    return cleaned


def drop_truncated_ids(events: list[ScreenEvent]) -> list[ScreenEvent]:
    """Removes IDs that are a cut-off reading of a longer one seen in the meeting.

    OCR sometimes loses the last digit ("User Story 17230|1" → ``17230``); if
    ``172301`` also shows up, ``17230`` is that same story misread.
    """
    seen = {i for e in events for i in e.visible_ids}
    truncated = {i for i in seen if any(o != i and o.startswith(i) for o in seen)}
    if not truncated:
        return events
    return [
        e.model_copy(update={"visible_ids": [i for i in e.visible_ids if i not in truncated]})
        for e in events
    ]
