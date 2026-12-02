"""RF-10: el agente de QA (create_agent + 7 componentes) con modelo y herramientas falsos."""

import ast
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from tests.unit.clientes_falsos import ModeloGuionado, pedir

from qa_historias.agentes import componentes_qa, herramientas_qa, qa
from qa_historias.agentes.cliente import ErrorDelModelo
from qa_historias.agentes.herramientas_qa import ArgsBuscar, ArgsHistoria, ArgsListarHistorias
from qa_historias.persistencia.repositorios import (
    HerramientaUsada,
    MarcasDelEntorno,
    MensajeConversacion,
    ResumenHistoria,
    ResumenReunion,
)

# --- Dobles ------------------------------------------------------------------------------


def marcas(modelos: list[str] | None = None, revision: bool = False) -> MarcasDelEntorno:
    return MarcasDelEntorno(
        reuniones=[
            ResumenReunion(
                id="r1",
                fecha=date(2026, 1, 5),
                participantes=["Ana"],
                procesada_en=None,
                historias=["HU-7"],
                tiene_video=False,
            )
        ],
        historias=[
            ResumenHistoria(id="HU-7", titulo="Pagos", reuniones=["r1"], en_revision=revision)
        ],
        tramos_sin_historia=1,
        modelos_embedding=modelos or [],
    )


def herramientas_falsas(ejecutadas: list[tuple[str, dict[str, Any]]]) -> list[BaseTool]:
    """Mismos nombres y esquemas Pydantic que las reales, sin base de datos."""

    def responder(nombre: str, args: Any) -> tuple[str, HerramientaUsada]:
        datos = args.model_dump(exclude_none=True)
        ejecutadas.append((nombre, datos))
        return (
            json.dumps([{"texto": f"resultado de {nombre}"}]),
            HerramientaUsada(nombre=nombre, argumentos=datos, resultados=1),
        )

    @tool(
        "listar_historias", args_schema=ArgsListarHistorias, response_format="content_and_artifact"
    )
    def listar_historias() -> tuple[str, HerramientaUsada]:
        """Lista historias."""
        return responder("listar_historias", ArgsListarHistorias())

    @tool("obtener_historia", args_schema=ArgsHistoria, response_format="content_and_artifact")
    def obtener_historia(historia_id: str) -> tuple[str, HerramientaUsada]:
        """Obtiene una historia."""
        return responder("obtener_historia", ArgsHistoria(historia_id=historia_id))

    @tool("buscar", args_schema=ArgsBuscar, response_format="content_and_artifact")
    def buscar(texto: str, limite: int = 8, **filtros: Any) -> tuple[str, HerramientaUsada]:
        """Busca."""
        return responder("buscar", ArgsBuscar(texto=texto, limite=limite, **filtros))

    @tool("ver_capturas", args_schema=ArgsHistoria, response_format="content_and_artifact")
    def ver_capturas(historia_id: str) -> tuple[str, HerramientaUsada]:
        """Capturas."""
        return responder("ver_capturas", ArgsHistoria(historia_id=historia_id))

    return [listar_historias, obtener_historia, buscar, ver_capturas]


@contextmanager
def sin_base() -> Iterator[Any]:
    raise AssertionError("las pruebas unitarias no abren conexiones")
    yield  # pragma: no cover


def correr(
    modelo: ModeloGuionado,
    ejecutadas: list[tuple[str, dict[str, Any]]] | None = None,
    previos: list[MensajeConversacion] | None = None,
    max_rondas: int = 6,
    lector: MarcasDelEntorno | None = None,
    modelo_embeddings: str = "emb-1",
    pregunta: str = "¿Qué casos tiene la HU-7?",
) -> list[qa.EventoAgente]:
    agente = qa.construir_agente(
        modelo,
        herramientas_falsas(ejecutadas if ejecutadas is not None else []),
        sin_base,
        modelo_embeddings,
        max_rondas,
        lector_marcas=lambda: lector or marcas(),
    )
    return list(qa.responder(pregunta, previos or [], agente))


NOMBRES = list(herramientas_qa.NOMBRES_HERRAMIENTAS)


# --- Ciclo del agente ------------------------------------------------------------------------


def test_respuesta_directa_en_streaming() -> None:
    eventos = correr(ModeloGuionado("No se habló de eso en las reuniones registradas."))
    textos = [e for e in eventos if isinstance(e, qa.EventoTexto)]
    assert len(textos) > 1  # llegó en trozos
    fin = eventos[-1]
    assert isinstance(fin, qa.EventoFin)
    assert fin.texto == "No se habló de eso en las reuniones registradas."
    assert fin.herramientas == []
    assert fin.rondas == 1


def test_ejecuta_las_herramientas_que_pide_el_modelo() -> None:
    ejecutadas: list[tuple[str, dict[str, Any]]] = []
    modelo = ModeloGuionado(
        [
            pedir("obtener_historia", {"historia_id": "HU-7"}, "a"),
            pedir("buscar", {"texto": "x"}, "b"),
        ],
        "La HU-7 tiene un caso (reunión r1, min 02:40).",
    )
    eventos = correr(modelo, ejecutadas)

    assert ejecutadas == [
        ("obtener_historia", {"historia_id": "HU-7"}),
        ("buscar", {"texto": "x", "limite": 8}),
    ]
    usadas = [e.herramienta.nombre for e in eventos if isinstance(e, qa.EventoHerramienta)]
    assert usadas == ["obtener_historia", "buscar"]
    fin = eventos[-1]
    assert isinstance(fin, qa.EventoFin)
    assert [h.nombre for h in fin.herramientas] == ["obtener_historia", "buscar"]
    assert fin.rondas == 2
    # Consumo: el plan + dos rondas del razonamiento (RNF-09).
    assert len(fin.consumo) == 3
    assert all(c.agente == "qa" and c.tokens_entrada == 100 for c in fin.consumo)

    # La segunda llamada lleva el pedido y los resultados, enlazados por id.
    segunda = modelo.llamadas[1]
    assert isinstance(segunda[-3], AIMessage) and len(segunda[-3].tool_calls) == 2
    assert isinstance(segunda[-2], ToolMessage) and segunda[-2].tool_call_id == "a"
    assert isinstance(segunda[-1], ToolMessage) and segunda[-1].tool_call_id == "b"
    assert "resultado de buscar" in str(segunda[-1].content)


def test_la_ultima_ronda_no_ofrece_herramientas() -> None:
    modelo = ModeloGuionado(
        [pedir("buscar", {"texto": "x"})],
        [pedir("buscar", {"texto": "y"}, "c2")],
        "Respuesta con lo que hay.",
    )
    eventos = correr(modelo, max_rondas=3)
    assert modelo.herramientas_ofrecidas[0] == NOMBRES
    assert modelo.herramientas_ofrecidas[-1] == []
    assert "Última ronda" in str(modelo.llamadas[-1][0].content)
    fin = eventos[-1]
    assert isinstance(fin, qa.EventoFin) and fin.rondas == 3


def test_argumentos_invalidos_vuelven_al_modelo_como_error() -> None:
    modelo = ModeloGuionado(
        [pedir("obtener_historia", {"historia_id": "no-es-id"})],
        [pedir("no_existe", {}, "c2")],
        "No pude consultar.",
    )
    eventos = correr(modelo)
    usadas = [e.herramienta for e in eventos if isinstance(e, qa.EventoHerramienta)]
    assert [u.nombre for u in usadas] == ["obtener_historia", "no_existe"]
    assert all(u.error for u in usadas)
    assert usadas[0].argumentos == {"historia_id": "no-es-id"}
    assert isinstance(eventos[-1], qa.EventoFin)


def test_incluye_el_historial_de_la_conversacion() -> None:
    ahora = datetime.now(UTC)
    previos = [
        MensajeConversacion(rol="usuario", texto="¿Y la HU-3?", en=ahora),
        MensajeConversacion(rol="asistente", texto="La HU-3 trata de pagos.", en=ahora),
    ]
    modelo = ModeloGuionado("Ok.")
    correr(modelo, previos=previos)
    vistos = [(type(m).__name__, m.content) for m in modelo.llamadas[0][1:]]
    assert vistos == [
        ("HumanMessage", "¿Y la HU-3?"),
        ("AIMessage", "La HU-3 trata de pagos."),
        ("HumanMessage", "¿Qué casos tiene la HU-7?"),
    ]


def test_error_del_proveedor_se_reporta_como_error_del_modelo() -> None:
    import openai

    caido = openai.APIConnectionError(request=__import__("httpx").Request("POST", "http://x"))
    with pytest.raises(ErrorDelModelo, match="agente de QA"):
        correr(ModeloGuionado(caido))


def test_reintentos_agotados_tambien_son_error_del_modelo() -> None:
    import httpx
    import openai

    def caido() -> Exception:
        return openai.APIConnectionError(request=httpx.Request("POST", "http://x"))

    modelo = ModeloGuionado(caido(), caido())
    agente = qa.construir_agente(
        modelo, herramientas_falsas([]), sin_base, "emb-1", 6, 1, lector_marcas=marcas
    )
    with pytest.raises(ErrorDelModelo):
        list(qa.responder("hola", [], agente))
    assert len(modelo.llamadas) == 2  # el intento + un reintento


# --- Componentes -----------------------------------------------------------------------------


def test_el_prompt_lleva_objetivo_plan_y_alertas() -> None:
    modelo = ModeloGuionado(
        "Ok.",
        plan={"pasos": [{"herramienta": "obtener_historia", "proposito": "ver la HU-7"}]},
    )
    correr(modelo, lector=marcas(modelos=["otro-modelo"], revision=True))
    sistema = modelo.llamadas[0][0]
    assert isinstance(sistema, SystemMessage)
    texto = str(sistema.content)
    assert "## Objetivo" in texto and "No se habló de eso" in texto
    assert "1. `obtener_historia`: ver la HU-7" in texto
    assert "`buscar` no encontrará resultados" in texto  # Coordinate: otro modelo de embeddings
    assert "marcados para revisión" in texto
    assert modelo.planes_pedidos == 1


def test_el_plan_ve_la_percepcion_y_las_marcas() -> None:
    modelo = ModeloGuionado("Ok.")
    agente = qa.construir_agente(
        modelo, herramientas_falsas([]), sin_base, "emb-1", 6, lector_marcas=marcas
    )
    estado = agente.invoke(
        {"messages": [HumanMessage(content="¿Qué se mostró en pantalla de la hu-7 en r1?")]}
    )
    percepcion = estado["percepcion"]
    assert percepcion.historias_mencionadas == ["HU-7"]
    assert percepcion.reuniones_mencionadas == ["r1"]
    assert percepcion.pistas_tipo == ["pantalla"]
    assert estado["objetivo"].pregunta.startswith("¿Qué se mostró")
    assert estado["marcas"].tramos_sin_historia == 1


def test_un_plan_invalido_no_detiene_al_agente() -> None:
    modelo = ModeloGuionado("Ok.", plan={"pasos": [{"herramienta": "borrar_todo"}]})
    eventos = correr(modelo)
    fin = eventos[-1]
    assert isinstance(fin, qa.EventoFin) and fin.texto == "Ok."
    assert "Plan sugerido" not in str(modelo.llamadas[0][0].content)


def test_la_percepcion_resume_lo_observado() -> None:
    modelo = ModeloGuionado([pedir("buscar", {"texto": "pagos"})], "Listo.")
    correr(modelo)
    sistema = str(modelo.llamadas[1][0].content)
    assert "## Lo observado hasta ahora" in sistema
    assert 'buscar({"texto": "pagos", "limite": 8}): 1 resultado(s)' in sistema


def test_la_memoria_no_reenvia_herramientas_de_turnos_pasados() -> None:
    previos_con_herramientas = [
        HumanMessage(content="¿Y la HU-3?"),
        AIMessage(content="", tool_calls=[pedir("listar_historias", {}, "v")]),
        ToolMessage(content="[]", tool_call_id="v"),
        AIMessage(content="La HU-3 trata de pagos."),
        HumanMessage(content="¿Y la HU-7?"),
    ]
    modelo = ModeloGuionado("Ok.")
    agente = qa.construir_agente(
        modelo, herramientas_falsas([]), sin_base, "emb-1", 6, lector_marcas=marcas
    )
    agente.invoke({"messages": previos_con_herramientas})
    vistos = [type(m).__name__ for m in modelo.llamadas[0][1:]]
    assert vistos == ["HumanMessage", "AIMessage", "HumanMessage"]


def test_el_grafo_muestra_los_componentes_como_nodos() -> None:
    agente = qa.construir_agente(
        ModeloGuionado(), herramientas_falsas([]), sin_base, "emb-1", 6, lector_marcas=marcas
    )
    nodos = set(agente.get_graph().nodes)
    for esperado in (
        "Objetivo.before_agent",
        "Coordinacion.before_agent",
        "Percepcion.before_agent",
        "Percepcion.before_model",
        "Planificacion.before_agent",
        "Razonamiento.before_model",
        "model",
        "tools",
    ):
        assert esperado in nodos, nodos


# --- Prompts y frontera ------------------------------------------------------------------------


def test_prompt_de_qa() -> None:
    prompt = componentes_qa.RUTA_PROMPT_QA.read_text(encoding="utf-8")
    assert "No se habló de eso en las reuniones registradas." in prompt
    assert "revisión" in prompt
    assert "minuto" in prompt


@pytest.mark.parametrize(
    "ruta", sorted((Path(componentes_qa.__file__).parent / "prompts").glob("*.md"))
)
def test_ningun_prompt_filtra_los_apendices(ruta: Path) -> None:
    # El criterio de las fases se mide con sim-2611 y el apéndice B.
    prompt = ruta.read_text(encoding="utf-8")
    for pista in (
        "HU-18",
        "HU-20",
        "HU-21",
        "50.000",
        "Workspace",
        "tarjeta",
        "13:05",
        "recuperar contraseña",
        "15:20",
    ):
        assert pista not in prompt


@pytest.mark.parametrize("modulo", [qa, herramientas_qa, componentes_qa])
def test_agente_y_herramientas_no_escriben(modulo: object) -> None:
    arbol = ast.parse(Path(modulo.__file__).read_text(encoding="utf-8"))  # type: ignore[attr-defined]
    usados = {nodo.attr for nodo in ast.walk(arbol) if isinstance(nodo, ast.Attribute)}
    prohibidos = {
        "guardar_reunion",
        "guardar_eventos",
        "agregar_mensajes",
        "crear_conversacion",
        "write_text",
        "write_bytes",
    }
    assert not usados & prohibidos


# --- Modo asíncrono (langgraph dev / Studio usa astream) -------------------------------------


def correr_async(modelo: ModeloGuionado, max_rondas: int = 6, reintentos: int = 0) -> Any:
    import asyncio

    agente = qa.construir_agente(
        modelo,
        herramientas_falsas([]),
        sin_base,
        "emb-1",
        max_rondas,
        reintentos,
        lector_marcas=lambda: marcas(modelos=["otro-modelo"]),
    )
    return asyncio.run(
        agente.ainvoke({"messages": [HumanMessage(content="¿Qué casos tiene la HU-7?")]})
    )


@pytest.mark.parametrize("reintentos", [0, 1])
def test_en_modo_asincrono_corre_los_siete_componentes(reintentos: int) -> None:
    # Regresión: sin awrap_model_call/awrap_tool_call, Studio fallaba con NotImplementedError.
    modelo = ModeloGuionado(
        [pedir("obtener_historia", {"historia_id": "HU-7"}, "a"), pedir("no_existe", {}, "b")],
        "Listo.",
        plan={"pasos": [{"herramienta": "obtener_historia", "proposito": "ver la HU-7"}]},
    )
    estado = correr_async(modelo, reintentos=reintentos)

    assert estado["messages"][-1].content == "Listo."
    assert estado["objetivo"].pregunta == "¿Qué casos tiene la HU-7?"  # Goal
    assert estado["percepcion"].historias_mencionadas == ["HU-7"]  # Sense
    assert estado["alertas"]  # Coordinate
    assert estado["plan"].pasos[0].herramienta == "obtener_historia"  # Plan
    usadas = estado["herramientas_usadas"]  # Act
    assert [u.nombre for u in usadas] == ["obtener_historia", "no_existe"]
    assert usadas[0].error is None and usadas[1].error
    sistema = str(modelo.llamadas[1][0].content)  # Reason
    assert "1. `obtener_historia`: ver la HU-7" in sistema
    assert "## Lo observado hasta ahora" in sistema


def test_en_modo_asincrono_la_ultima_ronda_no_ofrece_herramientas() -> None:
    modelo = ModeloGuionado([pedir("buscar", {"texto": "x"})], "Con lo que hay.")
    estado = correr_async(modelo, max_rondas=2)
    assert modelo.herramientas_ofrecidas == [NOMBRES, []]
    assert estado["rondas"] == 2


def test_en_modo_asincrono_la_memoria_filtra_turnos_pasados() -> None:
    import asyncio

    modelo = ModeloGuionado("Ok.")
    agente = qa.construir_agente(
        modelo, herramientas_falsas([]), sin_base, "emb-1", 6, lector_marcas=marcas
    )
    asyncio.run(
        agente.ainvoke(
            {
                "messages": [
                    HumanMessage(content="¿Y la HU-3?"),
                    AIMessage(content="", tool_calls=[pedir("listar_historias", {}, "v")]),
                    ToolMessage(content="[]", tool_call_id="v"),
                    AIMessage(content="La HU-3 trata de pagos."),
                    HumanMessage(content="¿Y la HU-7?"),
                ]
            }
        )
    )
    assert [type(m).__name__ for m in modelo.llamadas[0][1:]] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
    ]
