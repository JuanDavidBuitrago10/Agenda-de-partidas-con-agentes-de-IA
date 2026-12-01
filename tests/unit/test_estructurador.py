"""RF-07 y reintento de RF-08: el agente estructurador con un cliente falso."""

import ast
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from tests.unit.clientes_falsos import ModeloGuionado
from tests.unit.salida_referencia import salida_referencia

from qa_historias.agentes import estructurador
from qa_historias.agentes.cliente import ErrorDelModelo
from qa_historias.agentes.estructurador import (
    RespuestaNoJson,
    cargar_prompt,
    extraer_json,
)
from qa_historias.dominio.modelos import LineaDeTiempo
from qa_historias.ingesta.base import leer_carpeta_reunion
from qa_historias.preprocesamiento.linea_tiempo import construir_linea_de_tiempo

JSON_VALIDO = json.dumps(salida_referencia(), ensure_ascii=False)


@pytest.fixture
def linea(dir_sim_2611: Path) -> LineaDeTiempo:
    reunion = leer_carpeta_reunion(dir_sim_2611)
    assert reunion.frames is not None
    return construir_linea_de_tiempo("sim-2611", reunion, reunion.frames, ZoneInfo("UTC"))


def correr(
    linea: LineaDeTiempo, modelo: ModeloGuionado, max_intentos: int = 2
) -> estructurador.SalidaCrudaEstructurador:
    return estructurador.estructurar(linea, modelo, max_intentos)


# --- Prompt ----------------------------------------------------------------------------


def test_prompt_vive_en_su_archivo() -> None:
    assert estructurador.RUTA_PROMPT.name == "estructurador.md"
    assert estructurador.RUTA_PROMPT.parent.name == "prompts"


def test_prompt_incluye_el_esquema_del_contrato() -> None:
    prompt = cargar_prompt()
    for campo in ("historia_id", "segmentos", "casos_de_prueba", "sin_asignar", "confianza_id"):
        assert campo in prompt
    assert '"additionalProperties": false' in prompt  # extra="forbid" llega al modelo


def test_prompt_no_filtra_respuestas_de_la_reunion_de_prueba() -> None:
    # El criterio de la fase se mide con sim-2611: el prompt no puede darle pistas.
    prompt = cargar_prompt()
    for pista in ("HU-18", "HU-20", "HU-21", "recuperar contraseña", "veinte", "15:20"):
        assert pista not in prompt


def test_envia_la_linea_de_tiempo_completa(linea: LineaDeTiempo) -> None:
    modelo = ModeloGuionado(JSON_VALIDO)
    correr(linea, modelo)
    sistema, usuario = modelo.llamadas[0]
    assert isinstance(sistema, SystemMessage)
    assert isinstance(usuario, HumanMessage)
    assert linea.model_dump_json(indent=2) in str(usuario.content)


# --- Respuesta ---------------------------------------------------------------------------


def test_devuelve_el_json_sin_validar(linea: LineaDeTiempo) -> None:
    salida = correr(linea, ModeloGuionado(JSON_VALIDO))
    assert json.loads(salida.json_texto) == salida_referencia()
    assert salida.intentos == 1
    assert len(salida.consumo) == 1
    assert salida.consumo[0].agente == "estructurador"
    assert salida.consumo[0].modelo == "modelo-falso"
    assert (salida.consumo[0].tokens_entrada, salida.consumo[0].tokens_salida) == (100, 50)


def test_acepta_json_envuelto_en_bloque_de_codigo(linea: LineaDeTiempo) -> None:
    salida = correr(linea, ModeloGuionado(f"```json\n{JSON_VALIDO}\n```"))
    assert json.loads(salida.json_texto) == salida_referencia()


def test_reintenta_una_vez_si_no_es_json(linea: LineaDeTiempo) -> None:
    modelo = ModeloGuionado("Claro, aquí está el resultado: {", JSON_VALIDO)
    salida = correr(linea, modelo)
    assert salida.intentos == 2
    assert len(salida.consumo) == 2  # se registra el costo de ambos intentos
    # El reintento le muestra al modelo su respuesta y el error.
    reintento = modelo.llamadas[1]
    assert isinstance(reintento[-2], AIMessage)
    assert "no es JSON válido" in str(reintento[-1].content)


def test_falla_con_error_claro_tras_dos_respuestas_invalidas(linea: LineaDeTiempo) -> None:
    modelo = ModeloGuionado("no es json", "tampoco")
    with pytest.raises(RespuestaNoJson, match="2 intentos"):
        correr(linea, modelo)
    assert len(modelo.llamadas) == 2  # no hay tercer intento


def test_los_intentos_son_configurables(linea: LineaDeTiempo) -> None:
    modelo = ModeloGuionado("uno", "dos", JSON_VALIDO)
    assert correr(linea, modelo, max_intentos=3).intentos == 3
    with pytest.raises(RespuestaNoJson, match="1 intentos"):
        correr(linea, ModeloGuionado("nada"), max_intentos=1)


def test_reintenta_fallos_transitorios_del_proveedor(linea: LineaDeTiempo) -> None:
    modelo = ModeloGuionado(_caida(), JSON_VALIDO)
    salida = estructurador.estructurar(linea, modelo, 2, max_reintentos_llm=1)
    assert salida.intentos == 1  # el reintento transitorio no cuenta como intento de JSON


def test_error_del_proveedor_sin_reintentos(linea: LineaDeTiempo) -> None:
    with pytest.raises(ErrorDelModelo, match="estructurador"):
        correr(linea, ModeloGuionado(_caida()))


def test_respuesta_vacia_es_error_del_modelo(linea: LineaDeTiempo) -> None:
    with pytest.raises(ErrorDelModelo, match="vacía"):
        correr(linea, ModeloGuionado("   "))


def _caida() -> Exception:
    import httpx
    import openai

    return openai.APIConnectionError(request=httpx.Request("POST", "http://x"))


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('  {"a": 1}\n', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
    ],
)
def test_extraer_json(texto: str, esperado: str) -> None:
    assert extraer_json(texto) == esperado


@pytest.mark.parametrize("texto", ["", "Aquí tienes: {}", '{"a": 1} y algo más'])
def test_extraer_json_rechaza(texto: str) -> None:
    with pytest.raises(ValueError):
        extraer_json(texto)


# --- Frontera agente / código ----------------------------------------------------------------


def test_el_agente_no_importa_persistencia_ni_escribe() -> None:
    # Revisa el código (no los comentarios): imports y llamadas que escriben.
    arbol = ast.parse(Path(estructurador.__file__).read_text(encoding="utf-8"))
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
