"""Specialists the QA agent orchestrates: they go back to the original source.

The QA agent only sees text already extracted (OCR, transcription). When that
text is not enough or looks misread, it asks a specialist to check the source:

- **Visual analyst**: looks at the screenshot of a minute with a vision model and
  answers a concrete question about it (the exact query, the list of criteria,
  which value a field had).
- **Ear**: transcribes a stretch of audio again with a transcription model, to
  confirm what was said.

Decisions:

- **One call each, no loops.** Only the orchestrator (the QA agent) reasons in
  rounds; a specialist answers once. Cost per question stays bounded.
- **The orchestrator chooses the model** from the catalog; the code checks it
  (``ModelCatalog``), charges the budget (``SpecialistBudget``) and refuses what
  is not allowed (``QA_PERMITIR_CAPTURAS``, ``QA_PERMITIR_AUDIO``).
- **Read-only.** Specialists read files of the meeting; nothing is written.
- **The files come through ``MeetingMedia``**, injected by whoever builds the
  agent (API, CLI). ``agents/`` does not know the folder layout, ffmpeg or the
  transcriber; tests pass a fake.
- Every answer is validated with Pydantic before it reaches the agent.
"""

import base64
import logging
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langsmith import traceable
from pydantic import BaseModel, Field, ValidationError

from qa_stories.agents.client import PROVIDER_ERRORS, ModelError, UsageRecorder
from qa_stories.agents.model_catalog import (
    Capability,
    ModelCatalog,
    SpecialistBudget,
)

log = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"
ANALYST_PROMPT_PATH = PROMPTS_DIR / "visual_analyst.md"

# A longer stretch would be a re-transcription of the meeting, not a check.
MAX_CLIP_S = 120


def _analyst_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """What the trace keeps of ``look_at_screen``: never the image bytes (the model
    call nested under it already carries the image) nor the budget object."""
    return {k: inputs.get(k) for k in ("question", "context", "model_id")}


def _ear_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {k: inputs.get(k) for k in ("meeting_id", "start_s", "end_s", "model_id")}


class ClipPhrase(BaseModel):
    t: str  # hh:mm:ss from the start of the recording
    text: str


class ClipTranscript(BaseModel):
    phrases: list[ClipPhrase]
    cost_usd: float | None = None


class MeetingMedia(Protocol):
    """Read access to a meeting's original files. Implemented in ``pipeline.py``."""

    def frame_bytes(self, meeting_id: str, frame: str) -> bytes:
        """The PNG of a frame, by the relative path stored in its screen event."""
        ...

    def transcribe_clip(
        self, meeting_id: str, start_s: int, end_s: int, model_id: str
    ) -> ClipTranscript:
        """``[start_s, end_s]`` of the meeting's audio, transcribed by ``model_id``."""
        ...


class SpecialistError(RuntimeError):
    """A specialist could not answer (provider error, empty answer, missing file)."""


class ScreenAnswer(BaseModel):
    answer: str = Field(min_length=1)


class SpecialistResult(BaseModel):
    model: str
    answer: str
    cost_usd: float | None = None


class ModelFactory(Protocol):
    def __call__(self, model_id: str, max_tokens: int, tag: str) -> BaseChatModel: ...


class Specialists:
    """What the orchestrator may use. One instance serves every question."""

    def __init__(
        self,
        catalog: ModelCatalog,
        media: MeetingMedia,
        model_for: ModelFactory,
        allow_screenshots: bool,
        allow_audio: bool,
        max_calls: int,
        max_usd: float,
        max_tokens: int,
        max_llm_retries: int = 0,
    ) -> None:
        self.catalog = catalog
        self.media = media
        self._model_for = model_for
        self.allow_screenshots = allow_screenshots and bool(catalog.with_capability("vision"))
        self.allow_audio = allow_audio and bool(catalog.with_capability("transcription"))
        self._max_calls = max_calls
        self._max_usd = max_usd
        self._max_tokens = max_tokens
        self._retries = max_llm_retries
        self._analyst_prompt = ANALYST_PROMPT_PATH.read_text(encoding="utf-8").rstrip()

    @property
    def capabilities(self) -> list[Capability]:
        enabled: list[Capability] = []
        if self.allow_screenshots:
            enabled.append("vision")
        if self.allow_audio:
            enabled.append("transcription")
        return enabled

    def new_budget(self) -> SpecialistBudget:
        return SpecialistBudget(self._max_calls, self._max_usd)

    def brief(self) -> str:
        """Section for the agent's prompt: models it may pick and the limits."""
        table = self.catalog.describe(self.capabilities)
        if not table:
            return ""
        return (
            "## Especialistas y modelos disponibles\n\n"
            "Puedes elegir el modelo de cada especialista según el caso: uno económico para "
            "algo simple y legible, uno más potente para una tabla densa, código largo o una "
            "imagen difícil. Si no indicas modelo, se usa el más económico.\n\n"
            f"{table}\n\n"
            f"Límite por pregunta: {self._max_calls} consultas a especialistas y "
            f"USD {self._max_usd:.2f}."
        )

    # --- Visual analyst -----------------------------------------------------------------

    # Each specialist call is its own named run. Called from a QA tool, LangSmith
    # nests it under that tool's run, so the whole question stays one trace.
    @traceable(
        name="visual_analyst",
        run_type="chain",
        tags=["agent:visual_analyst"],
        process_inputs=_analyst_inputs,
    )
    def look_at_screen(
        self,
        budget: SpecialistBudget,
        image: bytes,
        question: str,
        context: str,
        model_id: str | None,
    ) -> SpecialistResult:
        model = self.catalog.choose(model_id, "vision")
        budget.reserve()
        chat = self._model_for(model.id, self._max_tokens, "visual_analyst")
        messages: list[BaseMessage] = [
            SystemMessage(content=self._analyst_prompt),
            HumanMessage(
                content=[
                    {"type": "text", "text": f"{context}\n\nPregunta: {question}"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64," + base64.b64encode(image).decode()
                        },
                    },
                ]
            ),
        ]
        recorder = UsageRecorder("visual_analyst")
        text = self._invoke(chat, messages, recorder)
        cost = sum(u.cost_usd or 0 for u in recorder.usages) or None
        budget.spend(cost)
        try:
            answer = ScreenAnswer(answer=text.strip())
        except ValidationError as error:
            raise SpecialistError("El analista visual respondió vacío.") from error
        return SpecialistResult(model=model.id, answer=answer.answer, cost_usd=cost)

    def _invoke(
        self,
        chat: BaseChatModel,
        messages: list[BaseMessage],
        recorder: UsageRecorder,
    ) -> str:
        last: BaseException | None = None
        for _attempt in range(self._retries + 1):
            try:
                reply = chat.invoke(messages, RunnableConfig(callbacks=[recorder]))
                return reply.text if isinstance(reply.text, str) else str(reply.content)
            except PROVIDER_ERRORS as error:
                last = error
        raise ModelError(f"Falló el modelo del especialista: {last}")

    # --- Ear --------------------------------------------------------------------------

    @traceable(name="ear", run_type="chain", tags=["agent:ear"], process_inputs=_ear_inputs)
    def listen(
        self,
        budget: SpecialistBudget,
        meeting_id: str,
        start_s: int,
        end_s: int,
        model_id: str | None,
    ) -> tuple[str, ClipTranscript]:
        if end_s <= start_s:
            raise SpecialistError("El tramo termina antes de empezar.")
        if end_s - start_s > MAX_CLIP_S:
            raise SpecialistError(f"El tramo pasa de {MAX_CLIP_S} s: pide uno más corto.")
        model = self.catalog.choose(model_id, "transcription")
        budget.reserve()
        transcript = self.media.transcribe_clip(meeting_id, start_s, end_s, model.id)
        budget.spend(transcript.cost_usd)
        return model.id, transcript
