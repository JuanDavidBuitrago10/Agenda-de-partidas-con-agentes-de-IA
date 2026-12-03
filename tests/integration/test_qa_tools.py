"""RF-10: herramientas de solo lectura del agente de QA (``@tool``), contra Postgres."""

import json
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError
from tests.unit.fake_embeddings import FakeEmbeddings

from qa_stories.agents.qa_tools import (
    create_tools,
    read_marks,
    shared_connection,
)
from qa_stories.domain.models import ScreenEvent, Timeline, VoiceEvent
from qa_stories.persistence import repositories
from qa_stories.persistence.repositories import MeetingRow, ToolUse

pytestmark = pytest.mark.db

DbConnection = psycopg.Connection[tuple[Any, ...]]


def herramientas_de(connection: DbConnection) -> dict[str, BaseTool]:
    items = create_tools(lambda: nullcontext(connection), FakeEmbeddings())
    return {h.name: h for h in items}


@pytest.fixture
def tools(connection: DbConnection, base_con_sim_2611: Path) -> dict[str, BaseTool]:
    return herramientas_de(connection)


def ejecutar(tools: dict[str, BaseTool], name: str, **args: Any) -> tuple[Any, ToolUse]:
    """Invoca como lo hace el nodo de herramientas: con una llamada (``tool_call``)."""
    message = tools[name].invoke(
        {"type": "tool_call", "name": name, "args": args, "id": "llamada-1"}
    )
    assert isinstance(message, ToolMessage)
    assert isinstance(message.artifact, ToolUse)
    return json.loads(str(message.content)), message.artifact


def test_esquemas_pydantic_para_el_modelo(tools: dict[str, BaseTool]) -> None:
    assert list(tools) == [
        "listar_reuniones",
        "obtener_reunion",
        "listar_historias",
        "obtener_historia",
        "buscar",
        "ver_capturas",
    ]
    schema = tools["buscar"].tool_call_schema.model_json_schema()
    assert schema["required"] == ["text"]
    assert tools["buscar"].args_schema is not None
    completo = tools["buscar"].args_schema.model_json_schema()  # type: ignore[union-attr]
    assert completo["additionalProperties"] is False
    assert all(h.description for h in tools.values())


def guardar_reunion_sin_estructurar(connection: DbConnection) -> None:
    """Una reunión preprocesada (eventos) que nunca se estructuró ni se indexó."""
    timeline = Timeline(
        meeting_id="vid-prueba",
        meeting_date=date(2026, 12, 3),
        events=[
            VoiceEvent(t="00:00:05", speaker="Desconocido", text="Arrancamos la revisión."),
            ScreenEvent(t="00:00:05", frame="f/5.png", description="Tablero del sprint"),
            VoiceEvent(t="00:01:00", speaker="Desconocido", text="Pasemos al reporte."),
            VoiceEvent(t="00:02:30", speaker="Desconocido", text="Eso queda para mañana."),
        ],
    )
    repositories.save_events(
        connection,
        MeetingRow(id="vid-prueba", meeting_date=date(2026, 12, 3), participants=[]),
        timeline,
    )


def test_listar_reuniones_incluye_las_que_no_tienen_historias(
    connection: DbConnection, tools: dict[str, BaseTool]
) -> None:
    guardar_reunion_sin_estructurar(connection)
    data, record = ejecutar(tools, "listar_reuniones")
    assert [(r["id"], r["status"]) for r in data] == [
        ("vid-prueba", "timeline_only"),
        ("sim-2611", "structured"),
    ]
    assert data[0]["stories"] == [] and data[0]["voice_events"] == 3
    assert data[0]["screen_events"] == 1 and data[0]["chunks"] == 0
    assert data[1]["stories"] == ["HU-18", "HU-20", "HU-21"] and data[1]["chunks"] > 0
    assert record.results == 2


def test_obtener_reunion_estructurada(tools: dict[str, BaseTool]) -> None:
    data, record = ejecutar(tools, "obtener_reunion", meeting_id="sim-2611", limit=5)
    assert data["meeting"]["status"] == "structured"
    assert [h["story_id"] for h in data["stories"]] == ["HU-18", "HU-20", "HU-21"]
    assert data["stories"][0]["segments"] and data["stories"][0]["summary"]
    assert data["unassigned_spans"] and "sin asignar" in data["unassigned_spans"][0]["text"]
    assert len(data["events"]) == 5 and data["truncated"] is True
    assert data["next_start"] >= data["events"][-1]["t"]
    assert "note" not in data
    assert record.results == 5


def test_obtener_reunion_sin_estructurar_lee_su_linea_de_tiempo(
    connection: DbConnection, tools: dict[str, BaseTool]
) -> None:
    guardar_reunion_sin_estructurar(connection)
    data, _ = ejecutar(tools, "obtener_reunion", meeting_id="vid-prueba")
    assert data["meeting"]["status"] == "timeline_only"
    assert data["stories"] == [] and data["unassigned_spans"] == []
    assert [(e["t"], e["type"]) for e in data["events"]] == [
        ("00:00:05", "voice"),
        ("00:00:05", "screen"),
        ("00:01:00", "voice"),
        ("00:02:30", "voice"),
    ]
    assert data["truncated"] is False and "next_start" not in data
    assert "sin estructurar" in data["note"]


def test_obtener_reunion_por_tramo(connection: DbConnection, tools: dict[str, BaseTool]) -> None:
    guardar_reunion_sin_estructurar(connection)
    data, record = ejecutar(
        tools, "obtener_reunion", meeting_id="vid-prueba", start="00:00:30", end="00:02:00"
    )
    assert [e["text"] for e in data["events"]] == ["Pasemos al reporte."]
    assert record.arguments == {
        "meeting_id": "vid-prueba",
        "start": "00:00:30",
        "end": "00:02:00",
        "limit": 60,
    }


def test_obtener_reunion_inexistente(tools: dict[str, BaseTool]) -> None:
    data, record = ejecutar(tools, "obtener_reunion", meeting_id="no-existe")
    assert "no está registrada" in data["note"]
    assert record.results == 0


def test_listar_historias(tools: dict[str, BaseTool]) -> None:
    data, record = ejecutar(tools, "listar_historias")
    assert [h["id"] for h in data] == ["HU-18", "HU-20", "HU-21"]
    assert data[0]["meetings"] == ["sim-2611"]
    assert record.results == 3


def test_obtener_historia(tools: dict[str, BaseTool]) -> None:
    data, record = ejecutar(tools, "obtener_historia", story_id="HU-18")
    [unico] = data["registros"]
    assert unico["meeting_id"] == "sim-2611"
    assert unico["needs_review"] is False
    minutes = [c["minute"] for c in unico["record"]["test_cases"]]
    assert "00:09:05" in minutes
    assert record.results == 1


def test_obtener_historia_inexistente(tools: dict[str, BaseTool]) -> None:
    data, record = ejecutar(tools, "obtener_historia", story_id="HU-99")
    assert data["registros"] == []
    assert "no está" in data["note"]
    assert record.results == 0


def test_buscar_con_filtros(tools: dict[str, BaseTool]) -> None:
    data, record = ejecutar(tools, "buscar", text="límite de filas", story_id="HU-21", limit=3)
    assert len(data) == 3
    assert {d["story_id"] for d in data} == {"HU-21"}
    assert all("start_minute" in d and d["meeting_id"] == "sim-2611" for d in data)
    assert record.arguments == {"text": "límite de filas", "story_id": "HU-21", "limit": 3}


def test_buscar_encuentra_tramos_sin_asignar(tools: dict[str, BaseTool]) -> None:
    data, _ = ejecutar(
        tools,
        "buscar",
        text="tramo sin asignar pendiente de revisar",
        fragment_type="record",
    )
    assert data[0]["story_id"] is None


def test_ver_capturas(tools: dict[str, BaseTool]) -> None:
    data, _ = ejecutar(tools, "ver_capturas", story_id="HU-21")
    assert [(c["frame"], c["t"]) for c in data] == [
        ("frames/sim-2611/1030.png", "00:10:30"),
        ("frames/sim-2611/1310.png", "00:13:10"),
    ]
    assert "límite de 50.000 filas" in data[1]["description"]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("buscar", {}),
        ("obtener_historia", {"story_id": "18"}),
        ("buscar", {"text": "x", "limit": 500}),
        ("buscar", {"text": "x", "fragment_type": "otro"}),
        ("obtener_reunion", {}),
        ("obtener_reunion", {"meeting_id": "sim-2611", "start": "5:00"}),
        ("obtener_reunion", {"meeting_id": "sim-2611", "limit": 500}),
    ],
)
def test_argumentos_invalidos_los_rechaza_pydantic(
    tools: dict[str, BaseTool], name: str, arguments: dict[str, Any]
) -> None:
    # El nodo de herramientas convierte este error en un mensaje para el modelo
    # (probado en tests/unit/test_agente_qa.py).
    with pytest.raises(ValidationError):
        tools[name].invoke(arguments)


def test_marcas_del_entorno(connection: DbConnection, base_con_sim_2611: Path) -> None:
    marks = read_marks(lambda: nullcontext(connection))
    assert [r.id for r in marks.meetings] == ["sim-2611"]
    assert [h.id for h in marks.stories] == ["HU-18", "HU-20", "HU-21"]
    assert marks.unassigned_spans > 0
    assert marks.embedding_models == ["falso-v1"]


def test_transaccion_de_solo_lectura(
    connection: DbConnection, base_con_sim_2611: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Si una herramienta intentara escribir, Postgres lo impediría.
    def consulta_maliciosa(c: DbConnection) -> list[object]:
        c.execute("DELETE FROM stories")
        return []

    monkeypatch.setattr(repositories, "list_stories", consulta_maliciosa)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        herramientas_de(connection)["listar_historias"].invoke({})
    fila = connection.execute("SELECT count(*) FROM stories").fetchone()
    assert fila is not None and fila[0] == 3


def test_herramientas_en_paralelo_sobre_una_conexion_compartida(
    connection: DbConnection, base_con_sim_2611: Path
) -> None:
    # Regresión: el nodo de herramientas corre en hilos las llamadas pedidas a la vez.
    # Sin candado, dos transaction() intercalados en la misma conexión lanzaban
    # psycopg.errors.OutOfOrderTransactionNesting (lo que pasaba en la API y en qa ask).
    from tests.unit.fake_clients import ScriptedModel, pedir

    from qa_stories.agents import qa

    factory = shared_connection(connection)
    llamadas = [
        pedir("obtener_historia", {"story_id": h}, f"c{i}")
        for i, h in enumerate(["HU-18", "HU-20", "HU-21", "HU-18", "HU-20", "HU-21"])
    ] + [pedir("buscar", {"text": "límite de filas"}, "b"), pedir("listar_historias", {}, "l")]
    for _ in range(5):  # una carrera no siempre se da a la primera
        agent = qa.build_agent(
            ScriptedModel(llamadas, "Listo."),
            create_tools(factory, FakeEmbeddings()),
            factory,
            "falso-v1",
            6,
            0,
        )
        events = list(qa.respond("¿Todo?", [], agent))
        end = events[-1]
        assert isinstance(end, qa.EndEvent)
        assert len(end.tools) == 8
        assert all(h.error is None for h in end.tools)
