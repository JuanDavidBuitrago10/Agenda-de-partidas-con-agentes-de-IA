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
from tests.unit.embeddings_falsos import EmbeddingsFalsos

from qa_historias.agentes.herramientas_qa import (
    conexion_compartida,
    crear_herramientas,
    leer_marcas,
)
from qa_historias.persistencia import repositorios
from qa_historias.persistencia.repositorios import HerramientaUsada

pytestmark = pytest.mark.db

Conexion = psycopg.Connection[tuple[Any, ...]]


def herramientas_de(conexion: Conexion) -> dict[str, BaseTool]:
    lista = crear_herramientas(lambda: nullcontext(conexion), EmbeddingsFalsos())
    return {h.name: h for h in lista}


@pytest.fixture
def herramientas(conexion: Conexion, base_con_sim_2611: Path) -> dict[str, BaseTool]:
    return herramientas_de(conexion)


def ejecutar(
    herramientas: dict[str, BaseTool], nombre: str, **args: Any
) -> tuple[Any, HerramientaUsada]:
    """Invoca como lo hace el nodo de herramientas: con una llamada (``tool_call``)."""
    mensaje = herramientas[nombre].invoke(
        {"type": "tool_call", "name": nombre, "args": args, "id": "llamada-1"}
    )
    assert isinstance(mensaje, ToolMessage)
    assert isinstance(mensaje.artifact, HerramientaUsada)
    return json.loads(str(mensaje.content)), mensaje.artifact


def test_esquemas_pydantic_para_el_modelo(herramientas: dict[str, BaseTool]) -> None:
    assert list(herramientas) == ["listar_historias", "obtener_historia", "buscar", "ver_capturas"]
    esquema = herramientas["buscar"].tool_call_schema.model_json_schema()
    assert esquema["required"] == ["texto"]
    assert herramientas["buscar"].args_schema is not None
    completo = herramientas["buscar"].args_schema.model_json_schema()  # type: ignore[union-attr]
    assert completo["additionalProperties"] is False
    assert all(h.description for h in herramientas.values())


def test_listar_historias(herramientas: dict[str, BaseTool]) -> None:
    datos, registro = ejecutar(herramientas, "listar_historias")
    assert [h["id"] for h in datos] == ["HU-18", "HU-20", "HU-21"]
    assert datos[0]["reuniones"] == ["sim-2611"]
    assert registro.resultados == 3


def test_obtener_historia(herramientas: dict[str, BaseTool]) -> None:
    datos, registro = ejecutar(herramientas, "obtener_historia", historia_id="HU-18")
    [unico] = datos["registros"]
    assert unico["reunion_id"] == "sim-2611"
    assert unico["revision"] is False
    minutos = [c["minuto"] for c in unico["registro"]["casos_de_prueba"]]
    assert "00:09:05" in minutos
    assert registro.resultados == 1


def test_obtener_historia_inexistente(herramientas: dict[str, BaseTool]) -> None:
    datos, registro = ejecutar(herramientas, "obtener_historia", historia_id="HU-99")
    assert datos["registros"] == []
    assert "no está" in datos["nota"]
    assert registro.resultados == 0


def test_buscar_con_filtros(herramientas: dict[str, BaseTool]) -> None:
    datos, registro = ejecutar(
        herramientas, "buscar", texto="límite de filas", historia_id="HU-21", limite=3
    )
    assert len(datos) == 3
    assert {d["historia_id"] for d in datos} == {"HU-21"}
    assert all("minuto_inicio" in d and d["reunion_id"] == "sim-2611" for d in datos)
    assert registro.argumentos == {"texto": "límite de filas", "historia_id": "HU-21", "limite": 3}


def test_buscar_encuentra_tramos_sin_asignar(herramientas: dict[str, BaseTool]) -> None:
    datos, _ = ejecutar(
        herramientas, "buscar", texto="tramo sin asignar pendiente de revisar", tipo="registro"
    )
    assert datos[0]["historia_id"] is None


def test_ver_capturas(herramientas: dict[str, BaseTool]) -> None:
    datos, _ = ejecutar(herramientas, "ver_capturas", historia_id="HU-21")
    assert [(c["frame"], c["t"]) for c in datos] == [
        ("frames/sim-2611/1030.png", "00:10:30"),
        ("frames/sim-2611/1310.png", "00:13:10"),
    ]
    assert "límite de 50.000 filas" in datos[1]["descripcion"]


@pytest.mark.parametrize(
    ("nombre", "argumentos"),
    [
        ("buscar", {}),
        ("obtener_historia", {"historia_id": "18"}),
        ("buscar", {"texto": "x", "limite": 500}),
        ("buscar", {"texto": "x", "tipo": "otro"}),
    ],
)
def test_argumentos_invalidos_los_rechaza_pydantic(
    herramientas: dict[str, BaseTool], nombre: str, argumentos: dict[str, Any]
) -> None:
    # El nodo de herramientas convierte este error en un mensaje para el modelo
    # (probado en tests/unit/test_agente_qa.py).
    with pytest.raises(ValidationError):
        herramientas[nombre].invoke(argumentos)


def test_marcas_del_entorno(conexion: Conexion, base_con_sim_2611: Path) -> None:
    marcas = leer_marcas(lambda: nullcontext(conexion))
    assert [r.id for r in marcas.reuniones] == ["sim-2611"]
    assert [h.id for h in marcas.historias] == ["HU-18", "HU-20", "HU-21"]
    assert marcas.tramos_sin_historia > 0
    assert marcas.modelos_embedding == ["falso-v1"]


def test_transaccion_de_solo_lectura(
    conexion: Conexion, base_con_sim_2611: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Si una herramienta intentara escribir, Postgres lo impediría.
    def consulta_maliciosa(c: Conexion) -> list[object]:
        c.execute("DELETE FROM historias")
        return []

    monkeypatch.setattr(repositorios, "listar_historias", consulta_maliciosa)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        herramientas_de(conexion)["listar_historias"].invoke({})
    fila = conexion.execute("SELECT count(*) FROM historias").fetchone()
    assert fila is not None and fila[0] == 3


def test_herramientas_en_paralelo_sobre_una_conexion_compartida(
    conexion: Conexion, base_con_sim_2611: Path
) -> None:
    # Regresión: el nodo de herramientas corre en hilos las llamadas pedidas a la vez.
    # Sin candado, dos transaction() intercalados en la misma conexión lanzaban
    # psycopg.errors.OutOfOrderTransactionNesting (lo que pasaba en la API y en qa ask).
    from tests.unit.clientes_falsos import ModeloGuionado, pedir

    from qa_historias.agentes import qa

    fabrica = conexion_compartida(conexion)
    llamadas = [
        pedir("obtener_historia", {"historia_id": h}, f"c{i}")
        for i, h in enumerate(["HU-18", "HU-20", "HU-21", "HU-18", "HU-20", "HU-21"])
    ] + [pedir("buscar", {"texto": "límite de filas"}, "b"), pedir("listar_historias", {}, "l")]
    for _ in range(5):  # una carrera no siempre se da a la primera
        agente = qa.construir_agente(
            ModeloGuionado(llamadas, "Listo."),
            crear_herramientas(fabrica, EmbeddingsFalsos()),
            fabrica,
            "falso-v1",
            6,
            0,
        )
        eventos = list(qa.responder("¿Todo?", [], agente))
        fin = eventos[-1]
        assert isinstance(fin, qa.EventoFin)
        assert len(fin.herramientas) == 8
        assert all(h.error is None for h in fin.herramientas)
