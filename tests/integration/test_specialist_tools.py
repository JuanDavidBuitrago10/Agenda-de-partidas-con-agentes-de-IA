"""Phase 5: the orchestrator's specialist tools, against Postgres, with fake models."""

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import psycopg
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from tests.unit.fake_clients import ScriptedModel
from tests.unit.fake_embeddings import FakeEmbeddings
from tests.unit.test_specialists import CATALOG, FakeMedia

from qa_stories.agents.qa_tools import create_tools
from qa_stories.agents.specialists import Specialists

pytestmark = pytest.mark.db

DbConnection = psycopg.Connection[tuple[Any, ...]]


class RecordingMedia(FakeMedia):
    def __init__(self) -> None:
        super().__init__()
        self.frames: list[tuple[str, str]] = []

    def frame_bytes(self, meeting_id: str, frame: str) -> bytes:
        self.frames.append((meeting_id, frame))
        return super().frame_bytes(meeting_id, frame)


def tools_with(
    connection: DbConnection,
    model: BaseChatModel,
    allow_screenshots: bool = True,
    allow_audio: bool = True,
    max_calls: int = 3,
) -> tuple[dict[str, BaseTool], RecordingMedia]:
    media = RecordingMedia()
    specialists = Specialists(
        CATALOG,
        media,
        lambda model_id, max_tokens, tag: model,
        allow_screenshots=allow_screenshots,
        allow_audio=allow_audio,
        max_calls=max_calls,
        max_usd=1.0,
        max_tokens=500,
    )
    items = create_tools(lambda: nullcontext(connection), FakeEmbeddings(), specialists)
    return {t.name: t for t in items}, media


def run(tools: dict[str, BaseTool], name: str, **args: Any) -> tuple[Any, ToolMessage]:
    message = tools[name].invoke({"type": "tool_call", "name": name, "args": args, "id": "1"})
    assert isinstance(message, ToolMessage)
    return json.loads(str(message.content)), message


@pytest.fixture
def db(connection: DbConnection, base_con_sim_2611: Path) -> DbConnection:
    return connection


def test_analyze_screen_looks_at_the_screen_showing_at_that_minute(db: DbConnection) -> None:
    tools, media = tools_with(db, ScriptedModel("Criterios: enlace por correo, 30 minutos"))

    data, message = run(
        tools,
        "analizar_pantalla",
        meeting_id="sim-2611",
        minute="00:01:30",
        question="¿Qué criterios se ven?",
        model="v/strong",
    )

    # At 01:30 the screen shown at 01:05 is still visible.
    assert media.frames == [("sim-2611", "frames/sim-2611/0105.png")]
    assert data["minuto_de_la_pantalla"] == "00:01:05"
    assert data["modelo"] == "v/strong"
    assert data["respuesta"].startswith("Criterios")
    assert data["presupuesto_restante"].startswith("2 consulta")
    assert message.artifact.arguments["model"] == "v/strong"
    assert (message.artifact.results, message.artifact.error) == (1, None)


def test_analyze_screen_reports_problems_to_the_agent(db: DbConnection) -> None:
    tools, _ = tools_with(db, ScriptedModel("ok"))

    before_any, _ = run(
        tools, "analizar_pantalla", meeting_id="sim-2611", minute="00:00:10", question="¿Qué hay?"
    )
    wrong_model, _ = run(
        tools,
        "analizar_pantalla",
        meeting_id="sim-2611",
        minute="00:01:30",
        question="¿Qué hay?",
        model="a/ear",
    )

    assert "No hay una captura" in before_any["error"]
    assert "Opciones" in wrong_model["error"]


def test_analyze_screen_stops_at_the_budget(db: DbConnection) -> None:
    tools, _ = tools_with(db, ScriptedModel("uno", "dos"), max_calls=1)
    args = {"meeting_id": "sim-2611", "minute": "00:01:30", "question": "¿Qué se ve?"}

    run(tools, "analizar_pantalla", **args)
    data, message = run(tools, "analizar_pantalla", **args)

    assert "Responde con lo que ya tienes" in data["error"]
    assert message.artifact.results == 0 and message.artifact.error == data["error"]


def test_listen_transcribes_a_stretch(db: DbConnection) -> None:
    tools, media = tools_with(db, ScriptedModel())

    data, _ = run(tools, "escuchar_tramo", meeting_id="sim-2611", start="00:36:10", end="00:36:40")

    assert media.clips == [("sim-2611", 2170, 2200, "a/ear")]
    assert data["frases"] == [{"t": "00:36:20", "text": "hay que apagar el Summary"}]


def test_specialist_tools_follow_the_permissions(db: DbConnection) -> None:
    assert "analizar_pantalla" not in tools_with(db, ScriptedModel(), allow_screenshots=False)[0]
    assert "escuchar_tramo" not in tools_with(db, ScriptedModel(), allow_audio=False)[0]
    without = {t.name for t in create_tools(lambda: nullcontext(db), FakeEmbeddings())}
    assert not without & {"analizar_pantalla", "escuchar_tramo"}


def test_each_question_gets_its_own_budget(db: DbConnection) -> None:
    model = ScriptedModel("uno", "dos")
    media = RecordingMedia()
    specialists = Specialists(
        CATALOG,
        media,
        lambda *_: model,
        allow_screenshots=True,
        allow_audio=False,
        max_calls=1,
        max_usd=1.0,
        max_tokens=500,
    )
    args = {"meeting_id": "sim-2611", "minute": "00:01:30", "question": "¿Qué se ve?"}
    for _question in range(2):
        tools = {
            t.name: t for t in create_tools(lambda: nullcontext(db), FakeEmbeddings(), specialists)
        }
        data, _ = run(tools, "analizar_pantalla", **args)
        assert "respuesta" in data


def test_the_analyst_reads_the_image_without_the_stored_description(db: DbConnection) -> None:
    # Independent check: given the stored text, a model tends to confirm it.
    model = ScriptedModel("ok")
    tools, _ = tools_with(db, model)

    run(tools, "analizar_pantalla", meeting_id="sim-2611", minute="00:01:30", question="¿Qué?")

    sent = str(model.llamadas[0][1].content)
    assert "Recuperar contraseña" not in sent  # the stored description of that screen
    assert "minuto 00:01:05" in sent
