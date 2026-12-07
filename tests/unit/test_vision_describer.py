"""Phase 3: screens described by a vision model, with OCR as evidence and fallback."""

import json
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langsmith.run_helpers import get_current_run_tree, tracing_context

from qa_stories.logs import _current_meeting, meeting_context
from qa_stories.preprocessing.frames import ExtractedFrame
from qa_stories.preprocessing.screen_ocr import OcrDescriber
from qa_stories.preprocessing.vision_describer import (
    CACHE_FILE,
    MAX_DESCRIPTION,
    ScreenReading,
    VisionDescriber,
    VisionUnavailable,
    compose,
    evidenced_ids,
    parse_reading,
)

READING = {
    "kind": "work item de una historia",
    "title": "User Story 172301 Ajustes",
    "content": "- Criterio 1: el swagger no muestra pwd\n- Criterio 2: el resto sigue igual",
}


class FakeOcr(OcrDescriber):
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def lines(self, image_path: Path) -> list[str]:
        return self._lines


class FakeReader:
    def __init__(self, *answers: str | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[bytes, str]] = []
        self._lock = threading.Lock()

    def __call__(self, image: bytes, text: str) -> tuple[str, float | None]:
        with self._lock:
            self.calls.append((image, text))
            answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer, 0.002


@pytest.fixture
def meeting(tmp_path: Path) -> Path:
    (tmp_path / "frames").mkdir()
    for name, content in (("a.png", b"image-a"), ("b.png", b"image-b")):
        (tmp_path / "frames" / name).write_bytes(content)
    return tmp_path


def frames() -> list[ExtractedFrame]:
    return [
        ExtractedFrame(t="00:35:14", frame="frames/a.png"),
        ExtractedFrame(t="00:36:00", frame="frames/b.png"),
    ]


def describer(reader: FakeReader, ocr_lines: list[str] | None = None) -> VisionDescriber:
    ocr = FakeOcr(ocr_lines if ocr_lines is not None else ["USER STORY 172301 Ajustes"])
    return VisionDescriber(reader, "v/cheap", ocr, workers=2, max_llm_retries=1)


# --- Pure pieces -------------------------------------------------------------------------


def test_parse_reading_accepts_a_json_fence() -> None:
    reading = parse_reading("```json\n" + json.dumps(READING) + "\n```")
    assert reading.kind == "work item de una historia"


def test_compose_puts_kind_and_title_first_and_masks_secrets() -> None:
    reading = ScreenReading(
        kind="consola", title="logs", content="url?pwd=Sup3rSecreta y ana@empresa.com"
    )
    text = compose(reading)
    assert text.startswith("consola · logs\n")
    assert "Sup3rSecreta" not in text and "ana@empresa.com" not in text


def test_compose_caps_the_description_between_lines() -> None:
    reading = ScreenReading(kind="lista", content="\n".join(f"fila {i:04d}" for i in range(2000)))
    text = compose(reading)
    assert len(text) <= MAX_DESCRIPTION and text.endswith(text.splitlines()[-1])
    assert text.splitlines()[-1].startswith("fila ")


def test_story_ids_need_ocr_evidence() -> None:
    reading = ScreenReading(kind="x", content="historia 172301 y también la historia 999999")
    # 999999 only exists in the model's text: it is not taken as evidence.
    assert evidenced_ids("USER STORY 172301", reading) == ["172301"]
    assert evidenced_ids("historia 172301", None) == ["172301"]


# --- Describing frames ----------------------------------------------------------------


def test_frames_get_the_vision_description_and_ocr_ids(meeting: Path) -> None:
    reader = FakeReader(json.dumps(READING))

    events = describer(reader).describe_many(frames(), meeting)

    assert [e.t for e in events] == ["00:35:14", "00:36:00"]
    assert events[0].description.startswith("work item de una historia · User Story 172301")
    assert "Criterio 2" in events[0].description
    assert events[0].visible_ids == ["172301"]
    image, hint = reader.calls[0]
    assert image in (b"image-a", b"image-b")
    assert "USER STORY 172301" in hint


def test_a_failed_reading_keeps_the_ocr_description(meeting: Path) -> None:
    reader = FakeReader(VisionUnavailable("caído"))

    events = describer(reader, ["Línea leída por OCR"]).describe_many(frames(), meeting)

    assert [e.description for e in events] == ["Línea leída por OCR"] * 2
    assert len(reader.calls) == 4  # first try + 1 retry, per frame


def test_an_answer_outside_the_contract_is_retried(meeting: Path) -> None:
    reader = FakeReader("esto no es json", json.dumps(READING))

    event = describer(reader).describe(frames()[0], meeting)

    assert "Criterio 1" in event.description
    assert len(reader.calls) == 2


def test_the_cache_avoids_paying_twice(meeting: Path) -> None:
    reader = FakeReader(json.dumps(READING))
    describer(reader).describe_many(frames(), meeting)
    assert (meeting / CACHE_FILE).is_file()

    again = FakeReader(VisionUnavailable("no debería llamarse"))
    events = describer(again).describe_many(frames(), meeting)

    assert again.calls == []
    assert "Criterio 1" in events[0].description


def test_another_model_does_not_reuse_the_cache(meeting: Path) -> None:
    describer(FakeReader(json.dumps(READING))).describe_many(frames(), meeting)
    reader = FakeReader(json.dumps(READING))
    other = VisionDescriber(reader, "v/strong", FakeOcr([]), workers=1)

    other.describe_many(frames(), meeting)

    assert len(reader.calls) == 2
    assert other.name == "vision:v/strong"


def test_vision_descriptions_are_not_pruned_like_ocr(meeting: Path) -> None:
    # OCR drops rows repeated across screens (interface); a vision description has no
    # interface rows, and a repeated table header must survive.
    events = describer(FakeReader(json.dumps(READING))).describe_many(frames(), meeting)
    assert describer(FakeReader("{}")).finish(events) == events


# --- Traceability --------------------------------------------------------------------------


def test_worker_threads_keep_the_meeting_and_the_parent_trace(meeting: Path) -> None:
    # Worker threads start with an empty context: without copying it, the log lines
    # lose the meeting_id and each screenshot becomes a loose trace in LangSmith.
    seen: list[tuple[str | None, str | None]] = []

    class ContextReader(FakeReader):
        def __call__(self, image: bytes, text: str) -> tuple[str, float | None]:
            run = get_current_run_tree()
            seen.append((_current_meeting.get(), run.name if run else None))
            return super().__call__(image, text)

    reader = ContextReader(json.dumps(READING))
    with meeting_context("vid-abc"), tracing_context(enabled=True, client=MagicMock()):
        describer(reader).describe_many(frames(), meeting)

    assert seen == [("vid-abc", "screen_description")] * 2
