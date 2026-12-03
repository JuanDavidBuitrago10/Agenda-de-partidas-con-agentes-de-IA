"""Configuración por variables de entorno (RNF-02, RNF-03)."""

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from qa_stories.config import MissingSetting, Settings

RAIZ = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def entorno_limpio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Aísla cada prueba de variables QA_* y del .env local del desarrollador."""
    import os

    for name in list(os.environ):
        if name.startswith("QA_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)  # sin .env en el directorio actual


def test_valores_por_defecto() -> None:
    config = Settings()
    assert config.mode == "simulado"
    assert config.data_dir == Path("data")
    assert config.structurer_model is None


def test_lee_variables_con_prefijo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODO", "real")
    monkeypatch.setenv("QA_MODELO_QA", "modelo-de-prueba")
    config = Settings()
    assert config.mode == "real"
    assert config.require("qa_model") == "modelo-de-prueba"


def test_lee_archivo_env(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("QA_MODELO_VISION=desde-archivo\n", encoding="utf-8")
    assert Settings().vision_model == "desde-archivo"


def test_modo_invalido_falla(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODO", "otro")
    with pytest.raises(ValueError):
        Settings()


def test_requerir_falla_con_mensaje_claro() -> None:
    with pytest.raises(MissingSetting, match="QA_MODELO_ESTRUCTURADOR"):
        Settings().require("structurer_model")


def test_env_example_documenta_todos_los_campos() -> None:
    # RNF-02: .env.example completo.
    text = (RAIZ / ".env.example").read_text(encoding="utf-8")
    documentadas = set(re.findall(r"^#?\s*(QA_[A-Z_]+)=", text, flags=re.MULTILINE))
    esperadas = {Settings.variable_of(field) for field in Settings.model_fields}
    assert esperadas <= documentadas, f"Faltan en .env.example: {esperadas - documentadas}"


def test_zona_horaria_por_defecto_y_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().tz.key == "UTC"
    monkeypatch.setenv("QA_ZONA_HORARIA", "America/Bogota")
    assert Settings().tz.key == "America/Bogota"


def test_zona_horaria_invalida(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_ZONA_HORARIA", "Marte/Olympus")
    with pytest.raises(ValueError, match="Zona horaria"):
        Settings()


def test_activar_trazas_respeta_el_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    # conftest deja LANGSMITH_TRACING=false: lo del entorno gana sobre el .env.
    from qa_stories.config import enable_tracing

    assert enable_tracing() is False
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert enable_tracing() is True


def test_env_example_documenta_langsmith() -> None:
    text = (RAIZ / ".env.example").read_text(encoding="utf-8")
    for variable in ("LANGSMITH_TRACING=", "LANGSMITH_API_KEY=", "LANGSMITH_AGENT_ID="):
        assert f"\n{variable}" in text
    assert "\nLANGSMITH_API_KEY=\n" in text  # la llave nunca va en el ejemplo


def test_log_file_defaults_to_data_logs_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QA_ARCHIVO_LOG", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.log_file == Path("data/logs/qa.log")
    assert settings.log_days == 14


def test_empty_log_file_means_no_file(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without the validator, "" would parse as Path(".") and opening it would fail.
    monkeypatch.setenv("QA_ARCHIVO_LOG", "")
    assert Settings().log_file is None


def test_log_days_must_be_at_least_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_DIAS_LOG", "0")
    with pytest.raises(ValidationError):
        Settings()
