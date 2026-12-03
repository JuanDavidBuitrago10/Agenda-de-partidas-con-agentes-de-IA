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
  samples in a row look alike). Scrolling or a slide transition does not
  produce a burst of near-identical frames, and a minimum gap between frames
  bounds the total.
- **Story IDs are read from the text**: Azure DevOps ("User Story 172301",
  "#172301") and the HU format ("HU-20"). They are stored canonical:
  ``172301`` and ``HU-20``. Work items of other kinds (incidents, PRs) are
  not stories and are ignored.
- **The description keeps only what helps and hides secrets.** Shared screens
  show passwords in URLs, internal hosts, chats. This text ends up in the
  timeline, which is sent to the model provider. So the description is
  limited to the top lines (window and tab titles) and the lines that mention
  a story, values after words like ``pwd``/``password``/``token``/``key`` are
  masked, and the length is capped.
- Everything runs locally; frames stay in the meeting folder under ``data/``,
  which git ignores (RNF-08).
"""

import logging
import re
import subprocess
from collections.abc import Iterator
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
MIN_GAP_S = 6
MAX_FRAMES = 400
FRAMES_DIR = "frames"

MIN_CONFIDENCE = 0.6
TOP_LINES = 3
MAX_DESCRIPTION = 400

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


def describe_lines(lines: list[str]) -> str:
    """Top lines plus the lines that mention a story, redacted and capped."""
    # The browser tab strip is noise (and may hold an e-mail); story IDs in it
    # still count, because visible_ids are read from the whole text.
    useful = [line for line in lines if not _is_tab_strip(line)]
    kept = useful[:TOP_LINES] + [line for line in useful[TOP_LINES:] if find_story_ids(line)]
    text = redact(" · ".join(dict.fromkeys(line.strip() for line in kept if line.strip())))
    return text[:MAX_DESCRIPTION]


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


def pick_scenes(samples: Iterator[tuple[float, Gray]]) -> list[float]:
    """Seconds at which the screen settled on something new.

    A screen counts once two samples in a row look alike; its time is the
    first of the two, when it appeared, so citations point to that moment.
    """
    kept: list[float] = []
    last_kept: Gray | None = None
    previous: tuple[float, Gray] | None = None
    for second, image in samples:
        if previous is None:
            kept.append(second)
            last_kept = image
        else:
            appeared, before = previous
            still = _share(image, before) <= STILL_SHARE
            is_new = last_kept is not None and _share(before, last_kept) > CHANGED_SHARE
            if still and is_new and appeared - kept[-1] >= MIN_GAP_S:
                kept.append(appeared)
                last_kept = before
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


class OcrDescriber(FrameDescriber):
    """Reads a frame's text with RapidOCR. The model loads on first use."""

    def __init__(self, model: OcrModel) -> None:
        self._model = model
        self._ocr: RapidOCR | None = None

    def lines(self, image_path: Path) -> list[str]:
        if self._ocr is None:
            self._ocr = self._model.load()
        result: Any
        result, _ = self._ocr(str(image_path))
        boxes = [r for r in (result or []) if float(r[2]) >= MIN_CONFIDENCE]
        # Top to bottom, then left to right, grouping boxes on the same line.
        boxes.sort(key=lambda r: (round(float(r[0][0][1]) / 12), float(r[0][0][0])))
        lines: list[str] = []
        last_row: int | None = None
        for box, text, _score in boxes:
            row = round(float(box[0][1]) / 12)
            if row == last_row and lines:
                lines[-1] += f" {text}"
            else:
                lines.append(str(text))
            last_row = row
        return lines

    def describe(self, frame: ExtractedFrame, meeting_folder: Path) -> ScreenEvent:
        lines = self.lines(meeting_folder / frame.frame)
        text = " ".join(lines)
        return ScreenEvent(
            t=frame.t,
            frame=frame.frame,
            description=describe_lines(lines) or "Pantalla sin texto legible",
            visible_ids=find_story_ids(text),
        )


def screen_events(
    video: Path, meeting_folder: Path, extractor: FrameExtractor, describer: FrameDescriber
) -> list[ScreenEvent]:
    events = [
        describer.describe(f, meeting_folder) for f in extractor.extract(video, meeting_folder)
    ]
    events.sort(key=lambda e: time_to_seconds(e.t))
    return drop_truncated_ids(events)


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
