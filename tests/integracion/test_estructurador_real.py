"""Criterio de la fase 3: el último criterio de RF-07 en 3 de 3 ejecuciones.

Llama al modelo real configurado en .env (QA_MODELO_ESTRUCTURADOR, vía
OpenRouter). Gasta tokens, por eso solo corre con:

    uv run pytest -m integracion -s

Con la reunión del apéndice A, el estructurador debe detectar HU-18 (dos
segmentos), HU-20 y HU-21, y dejar sin asignar el tramo 15:20 a 16:20.
"""

from pathlib import Path

import pytest
from tests.conftest import LLAVE_CONFIGURADA

from qa_historias import pipeline
from qa_historias.agentes.cliente import ClienteOpenRouter
from qa_historias.config import Configuracion
from qa_historias.dominio.modelos import tiempo_a_segundos
from qa_historias.ingesta.simulada import FuenteSimulada

pytestmark = pytest.mark.integracion

EJECUCIONES = 3


def s(t: str) -> int:
    return tiempo_a_segundos(t)


@pytest.fixture(scope="module")
def dir_datos(tmp_path_factory: pytest.TempPathFactory, dir_sim_2611_modulo: Path) -> Path:
    config = Configuracion()
    datos = tmp_path_factory.mktemp("datos")
    pipeline.ingerir(FuenteSimulada(dir_sim_2611_modulo.parent), "sim-2611", datos)
    pipeline.preprocesar("sim-2611", datos, config.zona)
    return datos


@pytest.fixture(scope="module")
def dir_sim_2611_modulo() -> Path:
    return Path(__file__).resolve().parents[2] / "fixtures" / "reuniones" / "sim-2611"


@pytest.mark.parametrize("ejecucion", range(1, EJECUCIONES + 1))
def test_criterio_rf07_con_modelo_real(dir_datos: Path, ejecucion: int) -> None:
    config = Configuracion()
    if not LLAVE_CONFIGURADA:
        pytest.skip("QA_OPENROUTER_API_KEY no está en .env")
    cliente = ClienteOpenRouter(LLAVE_CONFIGURADA, config.openrouter_url)
    resultado = pipeline.estructurar(
        "sim-2611",
        dir_datos,
        cliente,
        config.requerir("modelo_estructurador"),
        config.temperatura_estructurador,
        config.max_tokens_estructurador,
    )
    validacion = resultado.validacion
    historias = {v.registro.historia_id: v.registro for v in validacion.validos}

    # Para diagnosticar con -s si algo falla.
    print(f"\n[ejecución {ejecucion}] intentos={resultado.intentos}")
    for hid, r in historias.items():
        print(f"  {hid}: {[(x.inicio, x.fin) for x in r.segmentos]} conf={r.confianza_id}")
    for t in validacion.sin_asignar:
        print(f"  sin asignar {t.inicio}-{t.fin}: {t.motivo}")
    for r in validacion.rechazados:
        print(f"  RECHAZADO {r.historia_id}: {r.motivos}")

    # Ningún registro rechazado por RF-08.
    assert validacion.rechazados == []

    # Detecta exactamente HU-18, HU-20 y HU-21.
    assert set(historias) == {"HU-18", "HU-20", "HU-21"}

    # HU-18 tiene dos segmentos y el segundo cubre la vuelta de 09:05.
    hu18 = historias["HU-18"]
    assert len(hu18.segmentos) == 2
    assert any(s(x.inicio) <= s("00:09:05") <= s(x.fin) for x in hu18.segmentos)

    # El tramo 15:20 a 16:20 queda sin asignar...
    assert any(
        s(t.inicio) <= s("00:15:20") and s(t.fin) >= s("00:16:20") for t in validacion.sin_asignar
    ), "el tramo 15:20-16:20 no quedó en sin_asignar"
    # ... y no se lo atribuye a HU-21 aunque siga en pantalla.
    for segmento in historias["HU-21"].segmentos:
        assert s(segmento.fin) <= s("00:15:20"), "HU-21 se extiende sobre el tramo sin asignar"
