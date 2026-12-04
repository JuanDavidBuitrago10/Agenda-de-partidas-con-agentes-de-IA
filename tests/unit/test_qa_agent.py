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
from tests.unit.fake_clients import ScriptedModel, Truncated, pedir

from qa_stories.agents import qa, qa_components, qa_tools
from qa_stories.agents.client import ModelError
from qa_stories.agents.qa_tools import ListStoriesArgs, MomentArgs, SearchArgs, StoryArgs
from qa_stories.persistence.repositories import (
    ConversationMessage,
    EnvironmentMarks,
    MeetingSummary,
    StorySummary,
    ToolUse,
)

# --- Dobles ------------------------------------------------------------------------------


def marks(modelos: list[str] | None = None, needs_review: bool = False) -> EnvironmentMarks:
    return EnvironmentMarks(
        meetings=[
            MeetingSummary(
                id="r1",
                meeting_date=date(2026, 1, 5),
                participants=["Ana"],
                processed_at=None,
                stories=["HU-7"],
                has_video=False,
            )
        ],
        stories=[StorySummary(id="HU-7", title="Pagos", meetings=["r1"], in_review=needs_review)],
        unassigned_spans=1,
        embedding_models=modelos or [],
    )


def herramientas_falsas(ejecutadas: list[tuple[str, dict[str, Any]]]) -> list[BaseTool]:
    """Mismos nombres y esquemas Pydantic que las reales, sin base de datos."""

    def respond(name: str, args: Any) -> tuple[str, ToolUse]:
        data = args.model_dump(exclude_none=True)
        ejecutadas.append((name, data))
        return (
            json.dumps([{"text": f"resultado de {name}"}]),
            ToolUse(name=name, arguments=data, results=1),
        )

    @tool("list_stories", args_schema=ListStoriesArgs, response_format="content_and_artifact")
    def list_stories() -> tuple[str, ToolUse]:
        """Lista historias."""
        return respond("list_stories", ListStoriesArgs())

    @tool("get_story", args_schema=StoryArgs, response_format="content_and_artifact")
    def get_story(story_id: str) -> tuple[str, ToolUse]:
        """Obtiene una historia."""
        return respond("get_story", StoryArgs(story_id=story_id))

    @tool("search", args_schema=SearchArgs, response_format="content_and_artifact")
    def search(text: str, limit: int = 8, **filters: Any) -> tuple[str, ToolUse]:
        """Busca."""
        return respond("search", SearchArgs(text=text, limit=limit, **filters))

    @tool("get_screenshots", args_schema=StoryArgs, response_format="content_and_artifact")
    def view_screenshots(story_id: str) -> tuple[str, ToolUse]:
        """Capturas."""
        return respond("get_screenshots", StoryArgs(story_id=story_id))

    @tool("see_moment", args_schema=MomentArgs, response_format="content_and_artifact")
    def see_moment(meeting_id: str, minute: str, **window: Any) -> tuple[str, ToolUse]:
        """Momento."""
        return respond("see_moment", MomentArgs(meeting_id=meeting_id, minute=minute, **window))

    return [list_stories, get_story, search, view_screenshots, see_moment]


@contextmanager
def sin_base() -> Iterator[Any]:
    raise AssertionError("las pruebas unitarias no abren conexiones")
    yield  # pragma: no cover


def correr(
    model: ScriptedModel,
    ejecutadas: list[tuple[str, dict[str, Any]]] | None = None,
    previous: list[ConversationMessage] | None = None,
    max_rounds: int = 6,
    lector: EnvironmentMarks | None = None,
    embeddings_model: str = "emb-1",
    question: str = "¿Qué casos tiene la HU-7?",
    max_continuations: int = 0,
) -> list[qa.AgentEvent]:
    agent = qa.build_agent(
        model,
        herramientas_falsas(ejecutadas if ejecutadas is not None else []),
        sin_base,
        embeddings_model,
        max_rounds,
        marks_reader=lambda: lector or marks(),
        max_continuations=max_continuations,
    )
    return list(qa.respond(question, previous or [], agent))


NOMBRES = list(qa_tools.BASE_TOOL_NAMES)


# --- Ciclo del agente ------------------------------------------------------------------------


def test_respuesta_directa_en_streaming() -> None:
    events = correr(ScriptedModel("No se habló de eso en las reuniones registradas."))
    textos = [e for e in events if isinstance(e, qa.TextEvent)]
    assert len(textos) > 1  # llegó en trozos
    end = events[-1]
    assert isinstance(end, qa.EndEvent)
    assert end.text == "No se habló de eso en las reuniones registradas."
    assert end.tools == []
    assert end.rounds == 1


def test_truncated_answer_ends_with_a_notice() -> None:
    events = correr(ScriptedModel(Truncated("La HU-7 tiene estos casos:\n\n## 4.")))

    textos = "".join(e.text for e in events if isinstance(e, qa.TextEvent))
    end = events[-1]
    assert isinstance(end, qa.EndEvent)
    assert end.text == "La HU-7 tiene estos casos:\n\n## 4." + qa.TRUNCATED_NOTICE
    assert textos == end.text  # the web also receives the notice while streaming


def test_complete_answer_has_no_truncation_notice() -> None:
    events = correr(ScriptedModel("Respuesta completa."))
    end = events[-1]
    assert isinstance(end, qa.EndEvent) and end.text == "Respuesta completa."


def test_truncated_answer_after_tools_ends_with_a_notice() -> None:
    model = ScriptedModel([pedir("search", {"text": "x"})], Truncated("Encontré esto: 1."))
    events = correr(model)
    end = events[-1]
    assert isinstance(end, qa.EndEvent)
    assert [h.name for h in end.tools] == ["search"]
    assert end.text.endswith(qa.TRUNCATED_NOTICE)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"finish_reason": "length"}, True),
        # Streaming concatenates the chunk fields: this is what OpenRouter yields.
        ({"finish_reason": "lengthlength", "normalized_finish_reason": "lengthlength"}, True),
        ({"normalized_finish_reason": "length"}, True),
        ({"finish_reason": "stop"}, False),
        ({"finish_reason": "tool_calls"}, False),
        ({}, False),
    ],
)
def test_was_truncated_reads_the_finish_reason(metadata: dict[str, str], expected: bool) -> None:
    assert qa.was_truncated(AIMessage(content="x", response_metadata=metadata)) is expected


def test_ejecuta_las_herramientas_que_pide_el_modelo() -> None:
    ejecutadas: list[tuple[str, dict[str, Any]]] = []
    model = ScriptedModel(
        [
            pedir("get_story", {"story_id": "HU-7"}, "a"),
            pedir("search", {"text": "x"}, "b"),
        ],
        "La HU-7 tiene un caso (reunión r1, min 02:40).",
    )
    events = correr(model, ejecutadas)

    assert ejecutadas == [
        ("get_story", {"story_id": "HU-7"}),
        ("search", {"text": "x", "limit": 8}),
    ]
    used = [e.tool_use.name for e in events if isinstance(e, qa.ToolEvent)]
    assert used == ["get_story", "search"]
    end = events[-1]
    assert isinstance(end, qa.EndEvent)
    assert [h.name for h in end.tools] == ["get_story", "search"]
    assert end.rounds == 2
    # Consumo: el plan + dos rondas del razonamiento (RNF-09).
    assert len(end.usage) == 3
    assert all(c.agent == "qa" and c.input_tokens == 100 for c in end.usage)

    # La segunda llamada lleva el pedido y los resultados, enlazados por id.
    segunda = model.llamadas[1]
    assert isinstance(segunda[-3], AIMessage) and len(segunda[-3].tool_calls) == 2
    assert isinstance(segunda[-2], ToolMessage) and segunda[-2].tool_call_id == "a"
    assert isinstance(segunda[-1], ToolMessage) and segunda[-1].tool_call_id == "b"
    assert "resultado de search" in str(segunda[-1].content)


def test_la_ultima_ronda_no_ofrece_herramientas() -> None:
    model = ScriptedModel(
        [pedir("search", {"text": "x"})],
        [pedir("search", {"text": "y"}, "c2")],
        "Respuesta con lo que hay.",
    )
    events = correr(model, max_rounds=3)
    assert model.herramientas_ofrecidas[0] == NOMBRES
    assert model.herramientas_ofrecidas[-1] == []
    assert "Última ronda" in str(model.llamadas[-1][0].content)
    end = events[-1]
    assert isinstance(end, qa.EndEvent) and end.rounds == 3


def test_argumentos_invalidos_vuelven_al_modelo_como_error() -> None:
    model = ScriptedModel(
        [pedir("get_story", {"story_id": "no-es-id"})],
        [pedir("no_existe", {}, "c2")],
        "No pude consultar.",
    )
    events = correr(model)
    used = [e.tool_use for e in events if isinstance(e, qa.ToolEvent)]
    assert [u.name for u in used] == ["get_story", "no_existe"]
    assert all(u.error for u in used)
    assert used[0].arguments == {"story_id": "no-es-id"}
    assert isinstance(events[-1], qa.EndEvent)


def test_incluye_el_historial_de_la_conversacion() -> None:
    ahora = datetime.now(UTC)
    previous = [
        ConversationMessage(role="user", text="¿Y la HU-3?", at=ahora),
        ConversationMessage(role="assistant", text="La HU-3 trata de pagos.", at=ahora),
    ]
    model = ScriptedModel("Ok.")
    correr(model, previous=previous)
    seen = [(type(m).__name__, m.content) for m in model.llamadas[0][1:]]
    assert seen == [
        ("HumanMessage", "¿Y la HU-3?"),
        ("AIMessage", "La HU-3 trata de pagos."),
        ("HumanMessage", "¿Qué casos tiene la HU-7?"),
    ]


def test_error_del_proveedor_se_reporta_como_error_del_modelo() -> None:
    import openai

    caido = openai.APIConnectionError(request=__import__("httpx").Request("POST", "http://x"))
    with pytest.raises(ModelError, match="agente de QA"):
        correr(ScriptedModel(caido))


def test_reintentos_agotados_tambien_son_error_del_modelo() -> None:
    import httpx
    import openai

    def caido() -> Exception:
        return openai.APIConnectionError(request=httpx.Request("POST", "http://x"))

    model = ScriptedModel(caido(), caido())
    agent = qa.build_agent(
        model, herramientas_falsas([]), sin_base, "emb-1", 6, 1, marks_reader=marks
    )
    with pytest.raises(ModelError):
        list(qa.respond("hola", [], agent))
    assert len(model.llamadas) == 2  # el intento + un reintento


# --- Componentes -----------------------------------------------------------------------------


def test_el_prompt_lleva_objetivo_plan_y_alertas() -> None:
    model = ScriptedModel(
        "Ok.",
        plan={"steps": [{"tool_use": "get_story", "purpose": "ver la HU-7"}]},
    )
    correr(model, lector=marks(modelos=["otro-modelo"], needs_review=True))
    sistema = model.llamadas[0][0]
    assert isinstance(sistema, SystemMessage)
    text = str(sistema.content)
    assert "## Objetivo" in text and "No se habló de eso" in text
    assert "1. `get_story`: ver la HU-7" in text
    assert "`search` no encontrará resultados" in text  # Coordinate: otro modelo de embeddings
    assert "marcados para revisión" in text
    assert model.plans_requested == 1


def test_el_plan_ve_la_percepcion_y_las_marcas() -> None:
    model = ScriptedModel("Ok.")
    agent = qa.build_agent(model, herramientas_falsas([]), sin_base, "emb-1", 6, marks_reader=marks)
    state = agent.invoke(
        {"messages": [HumanMessage(content="¿Qué se mostró en pantalla de la hu-7 en r1?")]}
    )
    perception = state["perception"]
    assert perception.mentioned_stories == ["HU-7"]
    assert perception.mentioned_meetings == ["r1"]
    assert perception.type_hints == ["screen"]
    assert state["goal"].question.startswith("¿Qué se mostró")
    assert state["marks"].unassigned_spans == 1


def test_un_plan_invalido_no_detiene_al_agente() -> None:
    model = ScriptedModel("Ok.", plan={"steps": [{"tool_use": "borrar_todo"}]})
    events = correr(model)
    end = events[-1]
    assert isinstance(end, qa.EndEvent) and end.text == "Ok."
    assert "Plan sugerido" not in str(model.llamadas[0][0].content)


def test_la_percepcion_resume_lo_observado() -> None:
    model = ScriptedModel([pedir("search", {"text": "pagos"})], "Listo.")
    correr(model)
    sistema = str(model.llamadas[1][0].content)
    assert "## Lo observado hasta ahora" in sistema
    assert 'search({"text": "pagos", "limit": 8}): 1 resultado(s)' in sistema


def test_la_memoria_no_reenvia_herramientas_de_turnos_pasados() -> None:
    previos_con_herramientas = [
        HumanMessage(content="¿Y la HU-3?"),
        AIMessage(content="", tool_calls=[pedir("list_stories", {}, "v")]),
        ToolMessage(content="[]", tool_call_id="v"),
        AIMessage(content="La HU-3 trata de pagos."),
        HumanMessage(content="¿Y la HU-7?"),
    ]
    model = ScriptedModel("Ok.")
    agent = qa.build_agent(model, herramientas_falsas([]), sin_base, "emb-1", 6, marks_reader=marks)
    agent.invoke({"messages": previos_con_herramientas})
    seen = [type(m).__name__ for m in model.llamadas[0][1:]]
    assert seen == ["HumanMessage", "AIMessage", "HumanMessage"]


def test_el_grafo_muestra_los_componentes_como_nodos() -> None:
    agent = qa.build_agent(
        ScriptedModel(), herramientas_falsas([]), sin_base, "emb-1", 6, marks_reader=marks
    )
    nodos = set(agent.get_graph().nodes)
    for esperado in (
        "Goal.before_agent",
        "Coordinate.before_agent",
        "Sense.before_agent",
        "Sense.before_model",
        "Plan.before_agent",
        "Reason.before_model",
        "model",
        "tools",
    ):
        assert esperado in nodos, nodos


# --- Prompts y frontera ------------------------------------------------------------------------


def test_prompt_de_qa() -> None:
    prompt = qa_components.QA_PROMPT_PATH.read_text(encoding="utf-8")
    assert "No se habló de eso en las reuniones registradas." in prompt
    assert "revisión" in prompt
    assert "minuto" in prompt


@pytest.mark.parametrize(
    "path", sorted((Path(qa_components.__file__).parent / "prompts").glob("*.md"))
)
def test_ningun_prompt_filtra_los_apendices(path: Path) -> None:
    # El criterio de las fases se mide con sim-2611 y el apéndice B.
    prompt = path.read_text(encoding="utf-8")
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


@pytest.mark.parametrize("modulo", [qa, qa_tools, qa_components])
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


def correr_async(
    model: ScriptedModel, max_rounds: int = 6, reintentos: int = 0, max_continuations: int = 0
) -> Any:
    import asyncio

    agent = qa.build_agent(
        model,
        herramientas_falsas([]),
        sin_base,
        "emb-1",
        max_rounds,
        reintentos,
        marks_reader=lambda: marks(modelos=["otro-modelo"]),
        max_continuations=max_continuations,
    )
    return asyncio.run(
        agent.ainvoke({"messages": [HumanMessage(content="¿Qué casos tiene la HU-7?")]})
    )


@pytest.mark.parametrize("reintentos", [0, 1])
def test_en_modo_asincrono_corre_los_siete_componentes(reintentos: int) -> None:
    # Regresión: sin awrap_model_call/awrap_tool_call, Studio fallaba con NotImplementedError.
    model = ScriptedModel(
        [pedir("get_story", {"story_id": "HU-7"}, "a"), pedir("no_existe", {}, "b")],
        "Listo.",
        plan={"steps": [{"tool_use": "get_story", "purpose": "ver la HU-7"}]},
    )
    state = correr_async(model, reintentos=reintentos)

    assert state["messages"][-1].content == "Listo."
    assert state["goal"].question == "¿Qué casos tiene la HU-7?"  # Goal
    assert state["perception"].mentioned_stories == ["HU-7"]  # Sense
    assert state["alerts"]  # Coordinate
    assert state["plan"].steps[0].tool_use == "get_story"  # Plan
    used = state["tools_used"]  # Act
    assert [u.name for u in used] == ["get_story", "no_existe"]
    assert used[0].error is None and used[1].error
    sistema = str(model.llamadas[1][0].content)  # Reason
    assert "1. `get_story`: ver la HU-7" in sistema
    assert "## Lo observado hasta ahora" in sistema


def test_en_modo_asincrono_la_ultima_ronda_no_ofrece_herramientas() -> None:
    model = ScriptedModel([pedir("search", {"text": "x"})], "Con lo que hay.")
    state = correr_async(model, max_rounds=2)
    assert model.herramientas_ofrecidas == [NOMBRES, []]
    assert state["rounds"] == 2


def test_en_modo_asincrono_la_memoria_filtra_turnos_pasados() -> None:
    import asyncio

    model = ScriptedModel("Ok.")
    agent = qa.build_agent(model, herramientas_falsas([]), sin_base, "emb-1", 6, marks_reader=marks)
    asyncio.run(
        agent.ainvoke(
            {
                "messages": [
                    HumanMessage(content="¿Y la HU-3?"),
                    AIMessage(content="", tool_calls=[pedir("list_stories", {}, "v")]),
                    ToolMessage(content="[]", tool_call_id="v"),
                    AIMessage(content="La HU-3 trata de pagos."),
                    HumanMessage(content="¿Y la HU-7?"),
                ]
            }
        )
    )
    assert [type(m).__name__ for m in model.llamadas[0][1:]] == [
        "HumanMessage",
        "AIMessage",
        "HumanMessage",
    ]


# --- Orchestrator (phase 5) -------------------------------------------------------------------


def test_the_specialists_brief_reaches_the_system_prompt() -> None:
    model = ScriptedModel("Respuesta.")
    agent = qa.build_agent(
        model,
        herramientas_falsas([]),
        sin_base,
        "emb-1",
        6,
        marks_reader=marks,
        specialists_brief="## Especialistas y modelos disponibles\n\n| `v/cheap` |",
    )
    list(qa.respond("¿Qué query se mostró?", [], agent))

    system = str(model.llamadas[-1][0].content)
    assert "## Especialistas y modelos disponibles" in system
    assert "Cómo orquestar a los especialistas" in system  # from prompts/qa.md


def test_the_plan_leaves_no_pydantic_object_in_the_message() -> None:
    # The parsed plan used to stay inside the message and serializing it warned.
    import warnings

    model = ScriptedModel("Respuesta.")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        correr(model)
    assert model.plans_requested == 1


# --- Continuing a cut answer ------------------------------------------------------------------


def test_a_cut_answer_continues_where_it_stopped() -> None:
    model = ScriptedModel(
        [pedir("search", {"text": "criterios"})],
        Truncated("Criterios:\n1. Uno\n2. Do"),
        "s\n3. Tres",
    )
    events = correr(model, max_continuations=2)

    end = events[-1]
    assert isinstance(end, qa.EndEvent)
    assert end.text == "Criterios:\n1. Uno\n2. Dos\n3. Tres"
    assert qa.TRUNCATED_NOTICE not in end.text
    streamed = "".join(e.text for e in events if isinstance(e, qa.TextEvent))
    assert streamed == end.text  # the web gets one answer, without a seam
    # The continuation offers no tools and asks to go on from the cut text.
    assert model.herramientas_ofrecidas[-1] == []
    continuation = model.llamadas[-1]
    assert str(continuation[-2].content) == "Criterios:\n1. Uno\n2. Do"
    assert "Continúa exactamente donde" in str(continuation[-1].content)
    assert len(end.usage) == 4  # plan + 2 rounds + 1 continuation (RNF-09)


def test_continuations_stop_at_the_cap_and_report_it() -> None:
    model = ScriptedModel(Truncated("uno "), Truncated("dos "), "no se pide")
    events = correr(model, max_continuations=1)

    end = events[-1]
    assert isinstance(end, qa.EndEvent)
    assert end.text == "uno dos " + qa.TRUNCATED_NOTICE
    assert model.respuestas == ["no se pide"]


def test_a_complete_answer_is_not_continued() -> None:
    model = ScriptedModel("Completa.", "no se pide")
    events = correr(model, max_continuations=2)
    end = events[-1]
    assert isinstance(end, qa.EndEvent) and end.text == "Completa."
    assert model.respuestas == ["no se pide"]


def test_in_async_mode_a_cut_answer_continues_too() -> None:
    model = ScriptedModel(Truncated("parte uno, "), "parte dos.")
    state = correr_async(model, max_continuations=1)
    assert state["messages"][-1].content == "parte uno, parte dos."
