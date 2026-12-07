"""Phase 5: specialists that go back to the original screen or audio, without network."""

import base64
import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from langchain_core.language_models import BaseChatModel
from langsmith.run_helpers import tracing_context
from tests.unit.fake_clients import ScriptedModel

from qa_stories.agents.model_catalog import BudgetExceeded, ModelCatalog, UnknownModel
from qa_stories.agents.specialists import (
    MAX_CLIP_S,
    ClipPhrase,
    ClipTranscript,
    SpecialistError,
    Specialists,
)

CATALOG = ModelCatalog.from_json(
    json.dumps(
        [
            {"id": "v/cheap", "capabilities": ["vision"], "tier": "economico", "use_for": "simple"},
            {"id": "v/strong", "capabilities": ["vision"], "tier": "potente", "use_for": "difícil"},
            {
                "id": "a/ear",
                "capabilities": ["transcription"],
                "tier": "economico",
                "use_for": "audio",
            },
        ]
    )
)
PNG = b"\x89PNG fake image"


class FakeMedia:
    def __init__(self) -> None:
        self.clips: list[tuple[str, int, int, str]] = []

    def frame_bytes(self, meeting_id: str, frame: str) -> bytes:
        return PNG

    def transcribe_clip(
        self, meeting_id: str, start_s: int, end_s: int, model_id: str
    ) -> ClipTranscript:
        self.clips.append((meeting_id, start_s, end_s, model_id))
        return ClipTranscript(
            phrases=[ClipPhrase(t="00:36:20", text="hay que apagar el Summary")], cost_usd=0.01
        )


def build(
    model: BaseChatModel,
    allow_screenshots: bool = True,
    allow_audio: bool = True,
    catalog: ModelCatalog = CATALOG,
    max_calls: int = 3,
) -> tuple[Specialists, list[str], FakeMedia]:
    asked: list[str] = []
    media = FakeMedia()

    def model_for(model_id: str, max_tokens: int, tag: str) -> BaseChatModel:
        asked.append(model_id)
        return model

    specialists = Specialists(
        catalog,
        media,
        model_for,
        allow_screenshots=allow_screenshots,
        allow_audio=allow_audio,
        max_calls=max_calls,
        max_usd=1.0,
        max_tokens=500,
    )
    return specialists, asked, media


def content_of(model: ScriptedModel) -> list[Any]:
    human = model.llamadas[0][1]
    assert isinstance(human.content, list)
    return human.content


# --- Visual analyst --------------------------------------------------------------------


def test_visual_analyst_sends_the_image_and_the_question() -> None:
    model = ScriptedModel("```sql\nSELECT 1\n```")
    specialists, asked, _ = build(model)
    budget = specialists.new_budget()

    found = specialists.look_at_screen(budget, PNG, "¿Qué query se ve?", "Minuto 56:38", "v/strong")

    assert found.answer == "```sql\nSELECT 1\n```" and found.model == "v/strong"
    assert asked == ["v/strong"]
    text, image = content_of(model)
    assert "Minuto 56:38" in text["text"] and "¿Qué query se ve?" in text["text"]
    assert image["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert "Analista visual" in str(model.llamadas[0][0].content)
    assert budget.calls == 1


def test_visual_analyst_without_a_model_uses_the_cheapest() -> None:
    specialists, asked, _ = build(ScriptedModel("ok"))
    specialists.look_at_screen(specialists.new_budget(), PNG, "¿Qué se ve?", "", None)
    assert asked == ["v/cheap"]


def test_a_model_outside_the_catalog_is_refused_before_spending() -> None:
    specialists, asked, _ = build(ScriptedModel("ok"))
    budget = specialists.new_budget()
    with pytest.raises(UnknownModel):
        specialists.look_at_screen(budget, PNG, "¿Qué se ve?", "", "a/ear")
    assert asked == [] and budget.calls == 0


def test_an_empty_answer_is_an_error() -> None:
    specialists, _, _ = build(ScriptedModel("   "))
    with pytest.raises(SpecialistError, match="vacío"):
        specialists.look_at_screen(specialists.new_budget(), PNG, "¿Qué se ve?", "", None)


def test_provider_errors_become_model_errors() -> None:
    from qa_stories.agents.client import ModelError

    error = openai.APIConnectionError(request=httpx.Request("POST", "https://router.test"))
    specialists, _, _ = build(ScriptedModel(error))
    with pytest.raises(ModelError):
        specialists.look_at_screen(specialists.new_budget(), PNG, "¿Qué se ve?", "", None)


def test_the_budget_stops_the_specialists() -> None:
    specialists, _, _ = build(ScriptedModel("uno", "dos"), max_calls=1)
    budget = specialists.new_budget()
    specialists.look_at_screen(budget, PNG, "¿Qué se ve?", "", None)
    with pytest.raises(BudgetExceeded):
        specialists.look_at_screen(budget, PNG, "¿Qué se ve?", "", None)


# --- Ear ----------------------------------------------------------------------------


def test_the_ear_transcribes_a_stretch_with_the_chosen_model() -> None:
    specialists, _, media = build(ScriptedModel())
    budget = specialists.new_budget()

    model_id, transcript = specialists.listen(budget, "vid-x", 2180, 2200, None)

    assert model_id == "a/ear"
    assert media.clips == [("vid-x", 2180, 2200, "a/ear")]
    assert transcript.phrases[0].text == "hay que apagar el Summary"
    assert budget.calls == 1 and budget.spent_usd == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("start", "end", "message"), [(100, 100, "antes"), (0, MAX_CLIP_S + 1, "corto")]
)
def test_the_ear_refuses_bad_stretches(start: int, end: int, message: str) -> None:
    specialists, _, media = build(ScriptedModel())
    with pytest.raises(SpecialistError, match=message):
        specialists.listen(specialists.new_budget(), "vid-x", start, end, None)
    assert media.clips == []


# --- Permissions and the prompt section ---------------------------------------------


def test_capabilities_follow_the_permissions_and_the_catalog() -> None:
    assert build(ScriptedModel())[0].capabilities == ["vision", "transcription"]
    assert build(ScriptedModel(), allow_audio=False)[0].capabilities == ["vision"]
    only_vision = ModelCatalog(CATALOG.models[:1])
    assert build(ScriptedModel(), catalog=only_vision)[0].capabilities == ["vision"]


def test_brief_tells_the_agent_its_models_and_limits() -> None:
    brief = build(ScriptedModel(), allow_audio=False)[0].brief()
    assert "`v/cheap`" in brief and "`v/strong`" in brief and "a/ear" not in brief
    assert "3 consultas" in brief and "USD 1.00" in brief


def test_brief_is_empty_without_permissions() -> None:
    specialists = build(ScriptedModel(), allow_screenshots=False, allow_audio=False)[0]
    assert specialists.brief() == ""


def test_each_specialist_call_is_a_named_trace_without_the_image() -> None:
    client = MagicMock()
    specialists, _, _ = build(ScriptedModel("respuesta"))
    budget = specialists.new_budget()

    with tracing_context(enabled=True, client=client):
        specialists.look_at_screen(budget, PNG, "¿Qué query se ve?", "Minuto 56:38", None)
        specialists.listen(budget, "sim-1", 10, 40, None)

    runs = {c.kwargs["name"]: c.kwargs for c in client.create_run.call_args_list}
    analyst = runs["visual_analyst"]
    assert analyst["tags"] == ["agent:visual_analyst"]
    assert analyst["inputs"] == {
        "question": "¿Qué query se ve?",
        "context": "Minuto 56:38",
        "model_id": None,
    }
    # The model call is nested under the specialist's run, not a loose trace.
    assert runs["ScriptedModel"]["parent_run_id"] == analyst["id"]
    assert runs["ear"]["inputs"] == {
        "meeting_id": "sim-1",
        "start_s": 10,
        "end_s": 40,
        "model_id": None,
    }
