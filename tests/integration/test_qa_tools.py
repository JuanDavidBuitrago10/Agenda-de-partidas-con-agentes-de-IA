"""RF-10: herramientas de solo lectura del agente de QA (``@tool``), contra Postgres."""

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import psycopg
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError
from tests.unit.fake_embeddings import EmbeddingsFalsos

from qa_stories.agents.qa_tools import (
    conexion_compartida,
    crear_herramientas,
    leer_marcas,
)
from qa_stories.persistence import repositories
from qa_stories.persistence.repositories import ToolUse

pytestmark = pytest.mark.db

DbConnection = psycopg.Connection[tuple[Any, ...]]


def herramientas_de(connection: DbConnection) -> dict[str, BaseTool]:
    lista = crear_herramientas(lambda: nullcontext(connection), EmbeddingsFalsos())
    return {h.name: h for h in lista}


@pytest.fixture
def tools(connection: DbConnection, base_con_sim_2611: Path) -> dict[str, BaseTool]:
    return herramientas_de(connection)


def ejecutar(tools: dict[str, BaseTool], name: str, **args: Any) -> tuple[Any, ToolUse]:
    """Invoca como lo hace el nodo de herramientas: con una llamada (``tool_call``)."""
    mensaje = tools[name].invoke(
        {"type": "tool_call", "name": name, "args": args, "id": "llamada-1"}
    )
    assert isinstance(mensaje, ToolMessage)
    assert isinstance(mensaje.artifact, ToolUse)
    return json.loads(str(mensaje.content)), mensaje.artifact


def test_esquemas_pydantic_para_el_modelo(tools: dict[str, BaseTool]) -> None:
    assert list(tools) == ["listar_historias", "obtener_historia", "buscar", "ver_capturas"]
    esquema = tools["buscar"].tool_call_schema.model_json_schema()
    assert esquema["required"] == ["text"]
    assert tools["buscar"].args_schema is not None
    completo = tools["buscar"].args_schema.model_json_schema()  # type: ignore[union-attr]
    assert completo["additionalProperties"] is False
    assert all(h.description for h in tools.values())


def test_listar_historias(tools: dict[str, BaseTool]) -> None:
    datos, record = ejecutar(tools, "listar_historias")
    assert [h["id"] for h in datos] == ["HU-18", "HU-20", "HU-21"]
    assert datos[0]["meetings"] == ["sim-2611"]
    assert record.results == 3


def test_obtener_historia(tools: dict[str, BaseTool]) -> None:
    datos, record = ejecutar(tools, "obtener_historia", story_id="HU-18")
    [unico] = datos["registros"]
    assert unico["meeting_id"] == "sim-2611"
    assert unico["needs_review"] is False
    minutos = [c["minute"] for c in unico["record"]["test_cases"]]
    assert "00:09:05" in minutos
    assert record.results == 1


def test_obtener_historia_inexistente(tools: dict[str, BaseTool]) -> None:
    datos, record = ejecutar(tools, "obtener_historia", story_id="HU-99")
    assert datos["registros"] == []
    assert "no está" in datos["nota"]
    assert record.results == 0


def test_buscar_con_filtros(tools: dict[str, BaseTool]) -> None:
    datos, record = ejecutar(tools, "buscar", text="límite de filas", story_id="HU-21", limite=3)
    assert len(datos) == 3
    assert {d["story_id"] for d in datos} == {"HU-21"}
    assert all("start_minute" in d and d["meeting_id"] == "sim-2611" for d in datos)
    assert record.arguments == {"text": "límite de filas", "story_id": "HU-21", "limite": 3}


def test_buscar_encuentra_tramos_sin_asignar(tools: dict[str, BaseTool]) -> None:
    datos, _ = ejecutar(
        tools,
        "buscar",
        text="tramo sin asignar pendiente de revisar",
        fragment_type="record",
    )
    assert datos[0]["story_id"] is None


def test_ver_capturas(tools: dict[str, BaseTool]) -> None:
    datos, _ = ejecutar(tools, "ver_capturas", story_id="HU-21")
    assert [(c["frame"], c["t"]) for c in datos] == [
        ("frames/sim-2611/1030.png", "00:10:30"),
        ("frames/sim-2611/1310.png", "00:13:10"),
    ]
    assert "límite de 50.000 filas" in datos[1]["description"]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("buscar", {}),
        ("obtener_historia", {"story_id": "18"}),
        ("buscar", {"text": "x", "limite": 500}),
        ("buscar", {"text": "x", "fragment_type": "otro"}),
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
    marcas = leer_marcas(lambda: nullcontext(connection))
    assert [r.id for r in marcas.meetings] == ["sim-2611"]
    assert [h.id for h in marcas.stories] == ["HU-18", "HU-20", "HU-21"]
    assert marcas.unassigned_spans > 0
    assert marcas.embedding_models == ["falso-v1"]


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
    from tests.unit.fake_clients import ModeloGuionado, pedir

    from qa_stories.agents import qa

    fabrica = conexion_compartida(connection)
    llamadas = [
        pedir("obtener_historia", {"story_id": h}, f"c{i}")
        for i, h in enumerate(["HU-18", "HU-20", "HU-21", "HU-18", "HU-20", "HU-21"])
    ] + [pedir("buscar", {"text": "límite de filas"}, "b"), pedir("listar_historias", {}, "l")]
    for _ in range(5):  # una carrera no siempre se da a la primera
        agente = qa.construir_agente(
            ModeloGuionado(llamadas, "Listo."),
            crear_herramientas(fabrica, EmbeddingsFalsos()),
            fabrica,
            "falso-v1",
            6,
            0,
        )
        events = list(qa.responder("¿Todo?", [], agente))
        end = events[-1]
        assert isinstance(end, qa.EventoFin)
        assert len(end.tools) == 8
        assert all(h.error is None for h in end.tools)
