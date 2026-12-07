"""Screens described by a vision model (phase 3, RF-05).

OCR reads letters; a vision model understands the screen: which value belongs
to which field, a table's columns, a query with its indentation, a red 401 in
Postman, the list of acceptance criteria as a list. Each frame is read once,
while the meeting is processed, and the description goes into the timeline like
any other screen event: the structurer, the search and the QA agent use it
without knowing where it came from.

Decisions:

- **OCR still runs first, locally.** Story IDs (rule 2 of the validation) come
  from what OCR read, never from the model alone: a vision model can "complete"
  an ID that is not there. An ID the model reports counts only if OCR also read it.
- **If the model fails, the frame keeps its OCR description.** Processing a meeting
  never breaks because a provider is down; it is logged.
- **The output is JSON validated with Pydantic** (``ScreenReading``); an invalid
  answer is retried and then falls back to OCR, never "fixed" silently.
- **Secrets and e-mails are masked** in the description (``redact``), as with OCR:
  the timeline is sent to the model provider again later.
- **Cache per frame** (``vision_cache.json``, by image hash and model): processing
  the meeting again does not pay twice for the same screen.
- **Frames go in parallel** (``QA_HILOS_VISION``): one call per frame, about 80
  per meeting hour.
- The image leaves the machine. That is why this reader is only built with
  ``QA_PERMITIR_CAPTURAS=true`` (see ``cli.create_screen_reader``).
"""

import hashlib
import json
import logging
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from qa_stories.domain.models import ScreenEvent, find_story_ids
from qa_stories.preprocessing.frames import ExtractedFrame
from qa_stories.preprocessing.screen_ocr import (
    EMPTY_SCREEN,
    OcrDescriber,
    describe_lines,
    redact,
)
from qa_stories.preprocessing.vision import FrameDescriber

log = logging.getLogger(__name__)

CACHE_FILE = "vision_cache.json"
# Longer than OCR's 2500: the model keeps only content, and a list of criteria or
# endpoints is worth more than the cap saves. Still bounded: the whole timeline
# goes to the structurer.
MAX_DESCRIPTION = 3500
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


class VisionUnavailable(RuntimeError):
    """The vision model could not answer (provider error, timeout)."""


# (image PNG, text for the model) -> (model's text, USD if reported). Raises
# VisionUnavailable. Built where models are built (cli.py), so this module does
# not depend on agents/ or on a provider.
ImageReader = Callable[[bytes, str], tuple[str, float | None]]


class ScreenReading(BaseModel):
    """What the vision model must return for one screen."""

    model_config = ConfigDict(extra="ignore")

    kind: str = Field(min_length=1, max_length=120)
    title: str = Field(default="", max_length=300)
    content: str = ""


def parse_reading(text: str) -> ScreenReading:
    """The model's JSON, tolerating a ```json fence around it."""
    return ScreenReading.model_validate_json(_FENCE.sub("", text.strip()))


def compose(reading: ScreenReading) -> str:
    """Description stored in the timeline: what the screen is, then its content."""
    head = " · ".join(part.strip() for part in (reading.kind, reading.title) if part.strip())
    text = redact(f"{head}\n{reading.content.strip()}".strip())
    if len(text) <= MAX_DESCRIPTION:
        return text
    cut = text[:MAX_DESCRIPTION]
    return cut[: cut.rfind("\n")] if "\n" in cut else cut


def evidenced_ids(ocr_text: str, reading: ScreenReading | None) -> list[str]:
    """Story IDs read by OCR, plus those the model saw that OCR also read."""
    ids = find_story_ids(ocr_text)
    if reading is not None:
        for story_id in find_story_ids(f"{reading.title}\n{reading.content}"):
            if story_id not in ids and story_id in ocr_text:
                ids.append(story_id)
    return ids


class VisionDescriber(FrameDescriber):
    def __init__(
        self,
        read_image: ImageReader,
        model_id: str,
        ocr: OcrDescriber,
        workers: int = 4,
        max_llm_retries: int = 2,
    ) -> None:
        self._read_image = read_image
        self._model_id = model_id
        self._ocr = ocr
        self._workers = workers
        self._retries = max_llm_retries
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, str]] = {}
        self._calls = 0
        self._cost_usd = 0.0

    @property
    def name(self) -> str:
        return f"vision:{self._model_id}"

    # --- One frame ---------------------------------------------------------------------

    def describe(self, frame: ExtractedFrame, meeting_folder: Path) -> ScreenEvent:
        image_path = meeting_folder / frame.frame
        with self._lock:
            # RapidOCR is not documented as thread-safe: one frame at a time.
            lines = self._ocr.lines(image_path)
        ocr_text = " ".join(lines)
        image = image_path.read_bytes()
        reading = self._cached(image) or self._read(image, ocr_text, frame)
        if reading is None:
            return ScreenEvent(
                t=frame.t,
                frame=frame.frame,
                description=describe_lines(lines) or EMPTY_SCREEN,
                visible_ids=find_story_ids(ocr_text),
            )
        return ScreenEvent(
            t=frame.t,
            frame=frame.frame,
            description=compose(reading) or EMPTY_SCREEN,
            visible_ids=evidenced_ids(ocr_text, reading),
        )

    def _key(self, image: bytes) -> str:
        return f"{self._model_id}:{hashlib.sha256(image).hexdigest()}"

    def _cached(self, image: bytes) -> ScreenReading | None:
        with self._lock:
            saved = self._cache.get(self._key(image))
        return ScreenReading.model_validate(saved) if saved else None

    def _read(self, image: bytes, ocr_text: str, frame: ExtractedFrame) -> ScreenReading | None:
        hint = f"Texto leído por OCR (puede tener errores, úsalo solo de apoyo):\n{ocr_text[:2000]}"
        problem = ""
        for _attempt in range(self._retries + 1):
            try:
                text, cost = self._read_image(image, hint)
                with self._lock:
                    self._calls += 1
                    self._cost_usd += cost or 0
                reading = parse_reading(text)
            except VisionUnavailable as error:
                problem = f"error del proveedor: {error}"
                continue
            except ValidationError as error:
                problem = f"respuesta fuera del contrato: {error.errors()[:1]}"
                continue
            with self._lock:
                self._cache[self._key(image)] = reading.model_dump()
            return reading
        log.warning(
            "no se pudo leer la pantalla con visión; queda la lectura OCR",
            extra={"frame": frame.frame, "model": self._model_id, "problem": problem[:300]},
        )
        return None

    # --- All frames ----------------------------------------------------------------------

    @traceable(
        name="screen_description",
        run_type="chain",
        tags=["agent:screen_reader"],
        process_inputs=lambda inputs: {
            "meeting_id": inputs["meeting_folder"].name,
            "frames": len(inputs["frames"]),
        },
        process_outputs=lambda events: {"screens": len(events)},
    )
    def describe_many(
        self, frames: list[ExtractedFrame], meeting_folder: Path
    ) -> list[ScreenEvent]:
        cache_path = meeting_folder / CACHE_FILE
        if cache_path.is_file():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                log.warning("caché de visión ilegible: se ignora")
                self._cache = {}
        # Worker threads do not inherit context variables: each task runs in a copy
        # taken here, so its log lines keep the ``meeting_id`` and its trace nests
        # under this run instead of starting one trace per screenshot.
        tasks = [(copy_context(), frame) for frame in frames]
        with ThreadPoolExecutor(self._workers) as pool:
            events = list(
                pool.map(lambda task: task[0].run(self.describe, task[1], meeting_folder), tasks)
            )
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
        temporary.replace(cache_path)
        log.info(
            "pantallas descritas con visión",
            extra={
                "frames": len(frames),
                "model": self._model_id,
                "calls": self._calls,
                "cost_usd": round(self._cost_usd, 4),
            },
        )
        return events
