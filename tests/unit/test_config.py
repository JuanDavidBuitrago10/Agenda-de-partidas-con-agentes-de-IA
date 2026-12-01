"""Configuración por variables de entorno (RNF-02, RNF-03)."""

import re
from pathlib import Path

import pytest

from qa_historias.config import Configuracion, ConfiguracionIncompleta

RAIZ = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def entorno_limpio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Aísla cada prueba de variables QA_* y del .env local del desarrollador."""
    import os

    for nombre in list(os.environ):
        if nombre.startswith("QA_"):
            monkeypatch.delenv(nombre)
    monkeypatch.chdir(tmp_path)  # sin .env en el directorio actual


def test_valores_por_defecto() -> None:
    config = Configuracion()
    assert config.modo == "simulado"
    assert config.dir_datos == Path("datos")
    assert config.modelo_estructurador is None


def test_lee_variables_con_prefijo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODO", "real")
    monkeypatch.setenv("QA_MODELO_QA", "modelo-de-prueba")
    config = Configuracion()
    assert config.modo == "real"
    assert config.requerir("modelo_qa") == "modelo-de-prueba"


def test_lee_archivo_env(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("QA_MODELO_VISION=desde-archivo\n", encoding="utf-8")
    assert Configuracion().modelo_vision == "desde-archivo"


def test_modo_invalido_falla(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_MODO", "otro")
    with pytest.raises(ValueError):
        Configuracion()


def test_requerir_falla_con_mensaje_claro() -> None:
    with pytest.raises(ConfiguracionIncompleta, match="QA_MODELO_ESTRUCTURADOR"):
        Configuracion().requerir("modelo_estructurador")


def test_env_example_documenta_todos_los_campos() -> None:
    # RNF-02: .env.example completo.
    texto = (RAIZ / ".env.example").read_text(encoding="utf-8")
    documentadas = set(re.findall(r"^#?\s*(QA_[A-Z_]+)=", texto, flags=re.MULTILINE))
    esperadas = {f"QA_{campo.upper()}" for campo in Configuracion.model_fields}
    assert esperadas <= documentadas, f"Faltan en .env.example: {esperadas - documentadas}"


def test_zona_horaria_por_defecto_y_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Configuracion().zona.key == "UTC"
    monkeypatch.setenv("QA_ZONA_HORARIA", "America/Bogota")
    assert Configuracion().zona.key == "America/Bogota"


def test_zona_horaria_invalida(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_ZONA_HORARIA", "Marte/Olympus")
    with pytest.raises(ValueError, match="Zona horaria"):
        Configuracion()


def test_activar_trazas_respeta_el_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    # conftest deja LANGSMITH_TRACING=false: lo del entorno gana sobre el .env.
    from qa_historias.config import activar_trazas

    assert activar_trazas() is False
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert activar_trazas() is True


def test_env_example_documenta_langsmith() -> None:
    texto = (RAIZ / ".env.example").read_text(encoding="utf-8")
    for variable in ("LANGSMITH_TRACING=", "LANGSMITH_API_KEY=", "LANGSMITH_PROJECT="):
        assert f"\n{variable}" in texto
    assert "\nLANGSMITH_API_KEY=\n" in texto  # la llave nunca va en el ejemplo
