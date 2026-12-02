"""Criterio de la fase 3: el último criterio de RF-07 en 3 de 3 ejecuciones.

Llama al modelo real configurado en .env (QA_MODELO_ESTRUCTURADOR, vía
OpenRouter). Gasta tokens, por eso solo corre con:

    uv run pytest -m integration -s

Con la reunión del apéndice A, el estructurador debe detectar HU-18 (dos
segmentos), HU-20 y HU-21, y dejar sin asignar el tramo 15:20 a 16:20.
"""

from pathlib import Path

import pytest
from tests.conftest import LLAVE_CONFIGURADA

from qa_stories import pipeline
from qa_stories.agents.client import create_chat_model
from qa_stories.config import Settings
from qa_stories.domain.models import time_to_seconds
from qa_stories.ingestion.simulated import SimulatedSource

pytestmark = pytest.mark.integration

EJECUCIONES = 3


def s(t: str) -> int:
    return time_to_seconds(t)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory, dir_sim_2611_modulo: Path) -> Path:
    config = Settings()
    data = tmp_path_factory.mktemp("datos")
    pipeline.ingest(SimulatedSource(dir_sim_2611_modulo.parent), "sim-2611", data)
    pipeline.preprocess("sim-2611", data, config.tz)
    return data


@pytest.fixture(scope="module")
def dir_sim_2611_modulo() -> Path:
    return Path(__file__).resolve().parents[2] / "fixtures" / "meetings" / "sim-2611"


@pytest.mark.parametrize("ejecucion", range(1, EJECUCIONES + 1))
def test_criterio_rf07_con_modelo_real(data_dir: Path, ejecucion: int) -> None:
    if not LLAVE_CONFIGURADA:
        pytest.skip("QA_OPENROUTER_API_KEY no está en .env")
    config = Settings(openrouter_api_key=LLAVE_CONFIGURADA)  # type: ignore[arg-type]
    result = pipeline.structure(
        "sim-2611",
        data_dir,
        create_chat_model(config, "structurer"),
        config.structurer_max_attempts,
        config.max_llm_retries,
    )
    validation = result.validation
    stories = {v.record.story_id: v.record for v in validation.valid}

    # Para diagnosticar con -s si algo falla.
    print(f"\n[ejecución {ejecucion}] intentos={result.attempts}")
    for hid, r in stories.items():
        print(f"  {hid}: {[(x.start, x.end) for x in r.segments]} conf={r.id_confidence}")
    for t in validation.unassigned:
        print(f"  sin asignar {t.start}-{t.end}: {t.reason}")
    for r in validation.rejected:
        print(f"  RECHAZADO {r.story_id}: {r.reasons}")

    # Ningún registro rechazado por RF-08.
    assert validation.rejected == []

    # Detecta exactamente HU-18, HU-20 y HU-21.
    assert set(stories) == {"HU-18", "HU-20", "HU-21"}

    # HU-18 tiene dos segmentos y el segundo cubre la vuelta de 09:05.
    hu18 = stories["HU-18"]
    assert len(hu18.segments) == 2
    assert any(s(x.start) <= s("00:09:05") <= s(x.end) for x in hu18.segments)

    # El tramo 15:20 a 16:20 queda sin asignar...
    assert any(
        s(t.start) <= s("00:15:20") and s(t.end) >= s("00:16:20") for t in validation.unassigned
    ), "el tramo 15:20-16:20 no quedó en sin_asignar"
    # ... y no se lo atribuye a HU-21 aunque siga en pantalla.
    for segmento in stories["HU-21"].segments:
        assert s(segmento.end) <= s("00:15:20"), "HU-21 se extiende sobre el tramo sin asignar"
