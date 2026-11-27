"""Criterio de la fase 5: las 6 preguntas de prueba del apéndice B.

Usa el modelo de QA real (QA_MODELO_QA vía OpenRouter, gasta tokens) y los
embeddings reales, sobre la base de pruebas con sim-2611 guardada a partir de la
salida de referencia del estructurador. Revisión **por datos**: cada respuesta
debe contener los datos concretos que pide el apéndice (cifras, ID de historia,
minutos), no se juzga el estilo.

    uv run pytest -m integracion -k apendice -s
"""

import json
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import psycopg
import pytest
from tests.conftest import LLAVE_CONFIGURADA
from tests.unit.clientes_falsos import ClienteGuionado
from tests.unit.salida_referencia import salida_referencia

from qa_historias import pipeline
from qa_historias.agentes import qa
from qa_historias.agentes.cliente import ClienteOpenRouter
from qa_historias.agentes.herramientas_qa import HerramientasQA
from qa_historias.config import Configuracion
from qa_historias.ingesta.simulada import FuenteSimulada
from qa_historias.persistencia.db import aplicar_migraciones, conectar
from qa_historias.persistencia.embeddings import EmbeddingsLocales

pytestmark = [pytest.mark.integracion, pytest.mark.db]

NO_SE_HABLO = "no se habló de eso en las reuniones registradas"


@pytest.fixture(scope="module")
def entorno(url_pruebas: str, tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Base con sim-2611 + embeddings reales + cliente real, una vez para las 6 preguntas."""
    config = Configuracion()
    with psycopg.connect(url_pruebas, autocommit=True) as limpieza:
        limpieza.execute("DROP SCHEMA public CASCADE")
        limpieza.execute("CREATE SCHEMA public")
    conexion = conectar(url_pruebas)
    aplicar_migraciones(conexion)

    fixtures = Path(__file__).resolve().parents[2] / "fixtures" / "reuniones"
    datos = tmp_path_factory.mktemp("datos")
    embeddings = EmbeddingsLocales(config.requerir("modelo_embeddings"))
    pipeline.ingerir(FuenteSimulada(fixtures), "sim-2611", datos)
    pipeline.preprocesar("sim-2611", datos, ZoneInfo("UTC"))
    respuesta = json.dumps(salida_referencia(), ensure_ascii=False)
    pipeline.estructurar("sim-2611", datos, ClienteGuionado(respuesta), "m", 0.0, 1000)
    pipeline.guardar("sim-2611", datos, conexion, embeddings)

    if not LLAVE_CONFIGURADA:
        pytest.skip("QA_OPENROUTER_API_KEY no está en .env")
    cliente = ClienteOpenRouter(LLAVE_CONFIGURADA, config.openrouter_url)
    yield conexion, embeddings, cliente, config
    conexion.close()


def preguntar(entorno: Any, pregunta: str) -> qa.EventoFin:
    conexion, embeddings, cliente, config = entorno
    eventos = list(
        qa.responder(
            pregunta,
            [],
            cliente,
            HerramientasQA(conexion, embeddings),
            config.requerir("modelo_qa"),
            config.temperatura_qa,
            config.max_tokens_qa,
            config.max_rondas_qa,
        )
    )
    fin = eventos[-1]
    assert isinstance(fin, qa.EventoFin)
    print(f"\n### {pregunta}\n{fin.texto}")
    print("herramientas:", [(h.nombre, h.argumentos) for h in fin.herramientas])
    return fin


def normal(texto: str) -> str:
    return re.sub(r"\s+", " ", texto.lower())


def cita(texto: str, mmss: str) -> bool:
    """¿Cita el minuto ``mm:ss`` (también vale ``00:mm:ss``)?"""
    return re.search(rf"(?<!\d){re.escape(mmss)}(?!\d)", texto) is not None


def test_1_casos_de_prueba_de_hu18(entorno: Any) -> None:
    fin = preguntar(entorno, "¿Qué casos de prueba tiene la HU-18?")
    texto = normal(fin.texto)
    assert "perfil" in texto  # el caso de la vuelta en 09:05
    assert cita(fin.texto, "09:05")
    assert cita(fin.texto, "02:40")
    assert "dos veces" in texto or "usado" in texto
    assert "vencid" in texto
    assert "revelar" in texto or "no existe" in texto or "registrado" in texto
    assert fin.herramientas, "debe consultar la base, no responder de memoria"


def test_2_pendiente_de_confirmar(entorno: Any) -> None:
    fin = preguntar(entorno, "¿Qué quedó pendiente de confirmar?")
    texto = normal(fin.texto)
    assert "workspace" in texto
    assert "hu-20" in texto
    assert cita(fin.texto, "07:52") or cita(fin.texto, "08:20")


def test_3_limite_de_filas(entorno: Any) -> None:
    fin = preguntar(entorno, "¿Cuál es el límite de filas del CSV?")
    texto = normal(fin.texto)
    assert "50.000" in texto or "50000" in texto or "cincuenta mil" in texto
    assert "correo" in texto
    assert "hu-21" in texto
    assert cita(fin.texto, "13:05")


def test_4_cancelar_en_google(entorno: Any) -> None:
    fin = preguntar(entorno, "¿Qué pasa si el usuario cancela en Google?")
    texto = normal(fin.texto)
    assert "login" in texto
    assert "sin" in texto and "error" in texto
    assert "hu-20" in texto
    assert cita(fin.texto, "07:10")


def test_5_tema_no_tratado(entorno: Any) -> None:
    fin = preguntar(entorno, "¿Se habló de pagos con tarjeta?")
    assert NO_SE_HABLO in normal(fin.texto)


def test_6_tramo_sin_asignar(entorno: Any) -> None:
    fin = preguntar(entorno, "¿A qué historia pertenecen los mensajes de error más claros?")
    texto = normal(fin.texto)
    assert "ninguna historia" in texto or "no se asignó" in texto
    assert "pendiente" in texto or "revis" in texto
