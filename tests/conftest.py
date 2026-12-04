"""Fixtures de pytest compartidas por todas las pruebas."""

from pathlib import Path

import pytest

from qa_stories.config import Settings

RAIZ = Path(__file__).resolve().parents[1]
DIR_SIM_2611 = RAIZ / "fixtures" / "meetings" / "sim-2611"

# URL de la base configurada en .env, leída antes de que las fixtures la anulen.
# Las pruebas de base de datos la usan para derivar una base aparte (ver
# tests/integration/conftest.py); nunca escriben en la base de desarrollo.
_CONFIGURADA = Settings()
URL_BASE_CONFIGURADA = _CONFIGURADA.database_url
# Igual para la llave: solo la usan las pruebas de integración con modelos reales.
LLAVE_CONFIGURADA = (
    _CONFIGURADA.openrouter_api_key.get_secret_value() if _CONFIGURADA.openrouter_api_key else ""
)


@pytest.fixture(autouse=True)
def sin_efectos_externos(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ninguna prueba toca por accidente la base, el modelo ni los embeddings reales.

    Las variables vacías ganan sobre el .env local. Las pruebas que sí necesitan
    algo de esto lo configuran explícitamente.
    """
    monkeypatch.setenv("QA_DATABASE_URL", "")
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "")
    # Ni el servicio de videos real (las pruebas usan un transporte falso).
    monkeypatch.setenv("QA_WEB_VIDEOS_URL", "")
    monkeypatch.setenv("QA_WEB_VIDEOS_API_KEY", "")
    # Nor real OCR: tests that need it inject a reader or opt in.
    monkeypatch.setenv("QA_DETECTAR_HABLANTES", "false")
    monkeypatch.setenv("QA_LEER_PANTALLA", "false")
    # Nor screenshots or audio to a provider, nor the local catalog of models: tests
    # that need specialists build them with fakes.
    monkeypatch.setenv("QA_PERMITIR_CAPTURAS", "false")
    monkeypatch.setenv("QA_PERMITIR_AUDIO", "false")
    monkeypatch.setenv("QA_CATALOGO_MODELOS", "")
    # Nor log files in the repo: tests that check them pass a tmp_path.
    monkeypatch.setenv("QA_ARCHIVO_LOG", "")
    # Ninguna prueba manda trazas a LangSmith (activar_trazas respeta el entorno).
    monkeypatch.setenv("LANGSMITH_TRACING", "false")


@pytest.fixture
def dir_sim_2611() -> Path:
    """Carpeta con la reunión de ejemplo del apéndice A."""
    return DIR_SIM_2611
