"""Who is speaking, read from the Meet recording itself.

Whisper does not know who speaks. A Meet recording does: next to the shared
screen it shows **one tile with the active speaker and their name** at a fixed
spot (right side, under the picture). This module reads that name with local
OCR and assigns it to each transcribed phrase.

Decisions:

- **Local OCR, not a vision model.** The label is clean white text on a dark
  background: a small OCR model reads it with full confidence, for free, and
  no meeting image leaves the machine.
- **One pass over the video at one frame per second, cropping only the name
  label.** ffmpeg decodes and crops; Python only sees a few KB per frame.
- **OCR only when the label changes.** Consecutive crops are compared pixel by
  pixel; the speaker changes a few dozen times per hour, so a one-hour
  meeting needs a few dozen OCR calls, not 3600.
- **A phrase gets the name shown for most of its duration** (majority vote).
  Meet moves the highlight about a second after someone starts talking, so the
  window is shifted by ``LAG_S``.
- **Name variants are merged** ("Valentina Garzón" / "Valentina Garzon"): the
  most frequent spelling wins. Unreadable labels leave the speaker unknown
  rather than guessing.
- The label position is relative to the frame size (Meet's recording layout
  is the same at any resolution). If a meeting uses another layout, no name is
  read and phrases keep ``UNKNOWN_SPEAKER``: nothing breaks.
"""

import logging
import re
import subprocess
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from qa_stories.domain.models import VoiceEvent, time_to_seconds
from qa_stories.preprocessing.audio import AudioError, probe
from qa_stories.preprocessing.timeline import UNKNOWN_SPEAKER

if TYPE_CHECKING:
    from rapidocr_onnxruntime import RapidOCR

log = logging.getLogger(__name__)

# Name label of the active-speaker tile, as fractions of the frame
# (1440, 625, 480 x 60 px on a 1920 x 1080 recording).
LABEL_REGION = (0.75, 0.578, 0.25, 0.056)
SAMPLES_PER_SECOND = 1
# The label "changed" when more than this share of its pixels moved by more
# than PIXEL_DELTA levels. Measured on the real meeting: a new name changes
# ~3.4% of the pixels, the same name 0.00% (video noise stays far below 40).
PIXEL_DELTA = 40
CHANGE_THRESHOLD = 0.005
MIN_CONFIDENCE = 0.8
# Labels remembered to avoid reading the same name again (a meeting has few people).
MAX_SEEN_LABELS = 64
# Meet highlights the speaker about a second after they start talking.
LAG_S = 1.0
# When a phrase has no sample inside it, look this far back for the last name.
LOOKBACK_S = 3.0

_WORD = r"[^\W\d_](?:[^\W\d_]|['.-])*"
_NAME = re.compile(rf"^{_WORD}(?: {_WORD})*$", re.UNICODE)
# OCR sometimes adds stray marks between words ("Andrés : Pérez").
_STRAY = re.compile(r"(?<!\w)[^\w\s]+(?!\w)")

Gray = NDArray[np.uint8]
_UNSEEN: Any = object()


class SpeakerSpan(BaseModel):
    """A stretch of the video during which the panel showed one name."""

    model_config = ConfigDict(frozen=True)

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    name: str


class NameReader(ABC):
    """Reads the text of a cropped label. ``None`` if nothing legible."""

    @abstractmethod
    def read(self, image: Gray) -> str | None: ...


class OcrModel(BaseModel):
    """Recognition model given to RapidOCR (``QA_MODELO_OCR`` and ``QA_DICCIONARIO_OCR``).

    RapidOCR ships a Chinese + English recognizer: browser icons (bookmarks,
    favicons) came out as look-alike CJK characters ("品", "回") and accents
    were lost ("Ivan"). A Latin recognizer (PP-OCRv5 latin) has no CJK in its
    dictionary, reads Spanish, Portuguese and English accents, and was faster
    on the real meeting. Text detection stays RapidOCR's own: it is
    language-independent.
    """

    model_config = ConfigDict(frozen=True)

    recognizer: Path
    dictionary: Path

    def check(self) -> None:
        """Fails early, before the video is read, if a file is missing."""
        for file in (self.recognizer, self.dictionary):
            if not file.is_file():
                raise AudioError(
                    f"No existe el archivo del modelo OCR {file}. "
                    "Descárgalo como indica .env.example."
                )

    def load(self) -> "RapidOCR":
        from rapidocr_onnxruntime import RapidOCR

        return RapidOCR(rec_model_path=str(self.recognizer), rec_keys_path=str(self.dictionary))


class RapidOcrReader(NameReader):
    """RapidOCR (ONNX): small, local, no GPU. The model loads on first use.

    The label is upscaled 2x and padded before reading: compared on real Meet
    crops and synthetic ones, that was the only variant that read every name
    right (as is, text touching the edge got extra letters; without padding,
    words merged).
    """

    def __init__(self, model: OcrModel) -> None:
        self._model = model
        self._ocr: RapidOCR | None = None

    def read(self, image: Gray) -> str | None:
        import cv2

        if self._ocr is None:
            self._ocr = self._model.load()
        big = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(big, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        result: Any
        result, _ = self._ocr(padded)
        if not result:
            return None
        boxes = sorted(result, key=lambda r: float(r[0][0][0]))  # left to right
        if min(float(score) for _box, _text, score in boxes) < MIN_CONFIDENCE:
            return None
        return " ".join(str(text) for _box, text, _score in boxes)


def clean_name(text: str | None) -> str | None:
    """A plausible person name, or ``None`` (OCR noise, numbers, empty).

    Stray punctuation between words is dropped; anything with digits is not a
    name (clock, counters) and is rejected.
    """
    if text is None:
        return None
    name = " ".join(_STRAY.sub(" ", text).split())
    if not 2 <= len(name) <= 60 or not _NAME.match(name):
        return None
    return name


def _crop_box(width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = LABEL_REGION
    return int(width * x), int(height * y), int(width * w), int(height * h)


def video_size(video: Path) -> tuple[int, int]:
    output = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video),
        ],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    try:
        width, height = (int(v) for v in output.stdout.strip().split(",")[:2])
    except ValueError as error:
        raise AudioError(f"No se pudo leer el tamaño del video {video.name}") from error
    return width, height


def label_frames(video: Path) -> Iterator[tuple[float, Gray]]:
    """``(second, grayscale crop of the name label)`` once per second."""
    x, y, w, h = _crop_box(*video_size(video))
    command = [
        "ffmpeg", "-v", "error", "-i", str(video),
        "-vf", f"fps={SAMPLES_PER_SECOND},crop={w}:{h}:{x}:{y},format=gray",
        "-f", "rawvideo", "-",
    ]  # fmt: skip
    size = w * h
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout is not None
        index = 0
        while chunk := process.stdout.read(size):
            if len(chunk) < size:
                break
            yield index / SAMPLES_PER_SECOND, np.frombuffer(chunk, np.uint8).reshape(h, w)
            index += 1


def _changed_share(image: Gray, previous: Gray) -> float:
    diff = np.abs(image.astype(np.int16) - previous.astype(np.int16))
    return float(np.count_nonzero(diff > PIXEL_DELTA)) / diff.size


def read_samples(
    frames: Iterator[tuple[float, Gray]], reader: NameReader
) -> list[tuple[float, str | None]]:
    """One name (or ``None``) per frame.

    OCR runs only for a label never seen before: when the panel changes, the
    new crop is first compared with the labels already read (a meeting has a
    handful of people, and each one's label looks the same every time).
    """
    samples: list[tuple[float, str | None]] = []
    previous: Gray | None = None
    current: str | None = None
    seen: list[tuple[Gray, str | None]] = []
    ocr_calls = 0
    for second, image in frames:
        if previous is None or _changed_share(image, previous) > CHANGE_THRESHOLD:
            known = next(
                (name for label, name in seen if _changed_share(image, label) <= CHANGE_THRESHOLD),
                _UNSEEN,
            )
            if known is _UNSEEN:
                current = clean_name(reader.read(image))
                ocr_calls += 1
                seen.append((image, current))
                del seen[:-MAX_SEEN_LABELS]
            else:
                current = known
        previous = image
        samples.append((second, current))
    log.info("panel de hablante leído", extra={"frames": len(samples), "ocr_calls": ocr_calls})
    return samples


def _fold(name: str) -> str:
    """Case- and accent-insensitive key: "Garzón" and "garzon" are the same person."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(plain.casefold().split())


def to_spans(samples: list[tuple[float, str | None]]) -> list[SpeakerSpan]:
    """Collapses per-second samples into spans and merges spelling variants."""
    spellings: dict[str, Counter[str]] = {}
    for _, name in samples:
        if name:
            spellings.setdefault(_fold(name), Counter())[name] += 1
    canonical = {key: counts.most_common(1)[0][0] for key, counts in spellings.items()}

    spans: list[SpeakerSpan] = []
    step = 1 / SAMPLES_PER_SECOND
    for second, name in samples:
        if name is None:
            continue
        name = canonical[_fold(name)]
        if spans and spans[-1].name == name and second - spans[-1].end_s <= step + 1e-6:
            spans[-1] = spans[-1].model_copy(update={"end_s": second + step})
        else:
            spans.append(SpeakerSpan(start_s=second, end_s=second + step, name=name))
    return spans


def assign_speakers(events: list[VoiceEvent], spans: list[SpeakerSpan]) -> list[VoiceEvent]:
    """Gives each phrase with an unknown speaker the name shown while it was said.

    A phrase lasts until the next one starts. Names already known (Meet
    transcript) are never overwritten.
    """
    if not spans:
        return events
    starts = [time_to_seconds(e.t) for e in events]
    result = []
    for i, event in enumerate(events):
        if event.speaker != UNKNOWN_SPEAKER:
            result.append(event)
            continue
        start = starts[i] + LAG_S
        end = (starts[i + 1] if i + 1 < len(starts) else starts[i] + 5) + LAG_S
        overlap: dict[str, float] = {}
        for span in spans:
            seconds = min(end, span.end_s) - max(start, span.start_s)
            if seconds > 0:
                overlap[span.name] = overlap.get(span.name, 0.0) + seconds
        if overlap:
            name = max(overlap, key=lambda n: overlap[n])
        else:
            before = [s for s in spans if s.end_s <= start and start - s.end_s <= LOOKBACK_S]
            name = before[-1].name if before else UNKNOWN_SPEAKER
        result.append(event.model_copy(update={"speaker": name}))
    return result


def detect_speakers(video: Path, reader: NameReader) -> list[SpeakerSpan]:
    """Reads the Meet speaker panel of a whole video."""
    if not probe(video).duration_s:
        return []
    spans = to_spans(read_samples(label_frames(video), reader))
    log.info(
        "hablantes detectados",
        extra={"speakers": sorted({s.name for s in spans}), "spans": len(spans)},
    )
    return spans
