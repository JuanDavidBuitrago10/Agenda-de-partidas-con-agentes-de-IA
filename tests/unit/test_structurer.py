"""RF-07 y reintento de RF-08: el agente estructurador con un cliente falso."""

import ast
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from tests.unit.fake_clients import ScriptedModel
from tests.unit.reference_output import reference_output

from qa_stories.agents import structurer
from qa_stories.agents.client import ModelError
from qa_stories.agents.structurer import (
    NonJsonResponse,
    extract_json,
    load_prompt,
)
from qa_stories.domain.models import Timeline
from qa_stories.ingestion.base import read_meeting_folder
from qa_stories.preprocessing.timeline import build_timeline

JSON_VALIDO = json.dumps(reference_output(), ensure_ascii=False)


@pytest.fixture
def timeline(dir_sim_2611: Path) -> Timeline:
    reunion = read_meeting_folder(dir_sim_2611)
    assert reunion.frames is not None
    return build_timeline("sim-2611", reunion, reunion.frames, ZoneInfo("UTC"))


def correr(
    timeline: Timeline, model: ScriptedModel, max_attempts: int = 2
) -> structurer.RawStructurerOutput:
    return structurer.structure(timeline, model, max_attempts)


# --- Prompt ----------------------------------------------------------------------------


def test_prompt_vive_en_su_archivo() -> None:
    assert structurer.PROMPT_PATH.name == "structurer.md"
    assert structurer.PROMPT_PATH.parent.name == "prompts"


def test_prompt_incluye_el_esquema_del_contrato() -> None:
    prompt = load_prompt()
    for campo in ("story_id", "segments", "test_cases", "unassigned", "id_confidence"):
        assert campo in prompt
    assert '"additionalProperties": false' in prompt  # extra="forbid" llega al modelo


def test_prompt_no_filtra_respuestas_de_la_reunion_de_prueba() -> None:
    # El criterio de la fase se mide con sim-2611: el prompt no puede darle pistas.
    prompt = load_prompt()
    for pista in ("HU-18", "HU-20", "HU-21", "recuperar contraseña", "veinte", "15:20"):
        assert pista not in prompt


def test_envia_la_linea_de_tiempo_completa(timeline: Timeline) -> None:
    model = ScriptedModel(JSON_VALIDO)
    correr(timeline, model)
    sistema, usuario = model.llamadas[0]
    assert isinstance(sistema, SystemMessage)
    assert isinstance(usuario, HumanMessage)
    assert timeline.model_dump_json(indent=2) in str(usuario.content)


# --- Respuesta ---------------------------------------------------------------------------


def test_devuelve_el_json_sin_validar(timeline: Timeline) -> None:
    output = correr(timeline, ScriptedModel(JSON_VALIDO))
    assert json.loads(output.json_text) == reference_output()
    assert output.attempts == 1
    assert len(output.usage) == 1
    assert output.usage[0].agent == "estructurador"
    assert output.usage[0].model == "modelo-falso"
    assert (output.usage[0].input_tokens, output.usage[0].output_tokens) == (100, 50)


def test_acepta_json_envuelto_en_bloque_de_codigo(timeline: Timeline) -> None:
    output = correr(timeline, ScriptedModel(f"```json\n{JSON_VALIDO}\n```"))
    assert json.loads(output.json_text) == reference_output()


def test_reintenta_una_vez_si_no_es_json(timeline: Timeline) -> None:
    model = ScriptedModel("Claro, aquí está el resultado: {", JSON_VALIDO)
    output = correr(timeline, model)
    assert output.attempts == 2
    assert len(output.usage) == 2  # se registra el costo de ambos intentos
    # El reintento le muestra al modelo su respuesta y el error.
    reintento = model.llamadas[1]
    assert isinstance(reintento[-2], AIMessage)
    assert "no es JSON válido" in str(reintento[-1].content)


def test_falla_con_error_claro_tras_dos_respuestas_invalidas(timeline: Timeline) -> None:
    model = ScriptedModel("no es json", "tampoco")
    with pytest.raises(NonJsonResponse, match="2 intentos"):
        correr(timeline, model)
    assert len(model.llamadas) == 2  # no hay tercer intento


def test_los_intentos_son_configurables(timeline: Timeline) -> None:
    model = ScriptedModel("uno", "dos", JSON_VALIDO)
    assert correr(timeline, model, max_attempts=3).attempts == 3
    with pytest.raises(NonJsonResponse, match="1 intentos"):
        correr(timeline, ScriptedModel("nada"), max_attempts=1)


def test_reintenta_fallos_transitorios_del_proveedor(timeline: Timeline) -> None:
    model = ScriptedModel(_caida(), JSON_VALIDO)
    output = structurer.structure(timeline, model, 2, max_reintentos_llm=1)
    assert output.attempts == 1  # el reintento transitorio no cuenta como intento de JSON


def test_error_del_proveedor_sin_reintentos(timeline: Timeline) -> None:
    with pytest.raises(ModelError, match="estructurador"):
        correr(timeline, ScriptedModel(_caida()))


def test_respuesta_vacia_es_error_del_modelo(timeline: Timeline) -> None:
    with pytest.raises(ModelError, match="vacía"):
        correr(timeline, ScriptedModel("   "))


def _caida() -> Exception:
    import httpx
    import openai

    return openai.APIConnectionError(request=httpx.Request("POST", "http://x"))


@pytest.mark.parametrize(
    ("text", "esperado"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('  {"a": 1}\n', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
    ],
)
def test_extraer_json(text: str, esperado: str) -> None:
    assert extract_json(text) == esperado


@pytest.mark.parametrize("text", ["", "Aquí tienes: {}", '{"a": 1} y algo más'])
def test_extraer_json_rechaza(text: str) -> None:
    with pytest.raises(ValueError):
        extract_json(text)


# --- Frontera agente / código ----------------------------------------------------------------


def test_el_agente_no_importa_persistencia_ni_escribe() -> None:
    # Revisa el código (no los comentarios): imports y llamadas que escriben.
    arbol = ast.parse(Path(structurer.__file__).read_text(encoding="utf-8"))
    modulos = {
        nodo.module or "" for nodo in ast.walk(arbol) if isinstance(nodo, ast.ImportFrom)
    } | {
        alias.name
        for nodo in ast.walk(arbol)
        if isinstance(nodo, ast.Import)
        for alias in nodo.names
    }
    assert not any("persistencia" in m or "sqlalchemy" in m or "psycopg" in m for m in modulos)
    llamadas = {
        nodo.func.attr if isinstance(nodo.func, ast.Attribute) else getattr(nodo.func, "id", "")
        for nodo in ast.walk(arbol)
        if isinstance(nodo, ast.Call)
    }
    assert not llamadas & {"open", "write_text", "write_bytes", "mkdir", "unlink", "replace"}
