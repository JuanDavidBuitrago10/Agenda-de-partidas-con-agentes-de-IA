"""RF-07 y reintento de RF-08: el agente estructurador con un cliente falso."""

import ast
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from tests.unit.clientes_falsos import ClienteGuionado
from tests.unit.salida_referencia import salida_referencia

from qa_historias.agentes import estructurador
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
    linea: LineaDeTiempo, cliente: ClienteGuionado
) -> estructurador.SalidaCrudaEstructurador:
    return estructurador.estructurar(linea, cliente, "modelo-de-prueba", 0.0, 1000)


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
    cliente = ClienteGuionado(JSON_VALIDO)
    correr(linea, cliente)
    sistema, usuario = cliente.llamadas[0]
    assert sistema.rol == "system"
    assert usuario.rol == "user"
    assert linea.model_dump_json(indent=2) in usuario.contenido


# --- Respuesta ---------------------------------------------------------------------------


def test_devuelve_el_json_sin_validar(linea: LineaDeTiempo) -> None:
    salida = correr(linea, ClienteGuionado(JSON_VALIDO))
    assert json.loads(salida.json_texto) == salida_referencia()
    assert salida.intentos == 1
    assert len(salida.consumo) == 1


def test_acepta_json_envuelto_en_bloque_de_codigo(linea: LineaDeTiempo) -> None:
    salida = correr(linea, ClienteGuionado(f"```json\n{JSON_VALIDO}\n```"))
    assert json.loads(salida.json_texto) == salida_referencia()


def test_reintenta_una_vez_si_no_es_json(linea: LineaDeTiempo) -> None:
    cliente = ClienteGuionado("Claro, aquí está el resultado: {", JSON_VALIDO)
    salida = correr(linea, cliente)
    assert salida.intentos == 2
    assert len(salida.consumo) == 2  # se registra el costo de ambos intentos
    # El reintento le muestra al modelo su respuesta y el error.
    reintento = cliente.llamadas[1]
    assert reintento[-2].rol == "assistant"
    assert "no es JSON válido" in reintento[-1].contenido


def test_falla_con_error_claro_tras_dos_respuestas_invalidas(linea: LineaDeTiempo) -> None:
    cliente = ClienteGuionado("no es json", "tampoco")
    with pytest.raises(RespuestaNoJson, match="2 intentos"):
        correr(linea, cliente)
    assert len(cliente.llamadas) == 2  # no hay tercer intento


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
