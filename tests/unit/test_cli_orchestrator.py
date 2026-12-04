"""Phases 3 and 5: what the CLI builds from the configuration."""

import json

import pytest

from qa_stories import cli
from qa_stories.agents.model_catalog import CatalogError
from qa_stories.config import Settings
from qa_stories.preprocessing.screen_ocr import OcrDescriber
from qa_stories.preprocessing.speakers import OcrModel
from qa_stories.preprocessing.vision_describer import VisionDescriber

CATALOG = json.dumps(
    [{"id": "v/cheap", "capabilities": ["vision"], "tier": "economico", "use_for": "simple"}]
)


def settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for key in (
        "QA_CATALOGO_MODELOS",
        "QA_PERMITIR_CAPTURAS",
        "QA_PERMITIR_AUDIO",
        "QA_MODELO_VISION",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("QA_LEER_PANTALLA", "true")
    return Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.fixture(autouse=True)
def no_real_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "ocr_model", lambda config: OcrModel.__new__(OcrModel))


def test_without_a_catalog_there_are_no_specialists(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.create_specialists(settings(monkeypatch)) is None


def test_specialists_follow_the_permissions(monkeypatch: pytest.MonkeyPatch) -> None:
    off = cli.create_specialists(settings(monkeypatch, QA_CATALOGO_MODELOS=CATALOG))
    on = cli.create_specialists(
        settings(monkeypatch, QA_CATALOGO_MODELOS=CATALOG, QA_PERMITIR_CAPTURAS="true")
    )
    assert off is not None and off.capabilities == []
    assert on is not None and on.capabilities == ["vision"]


def test_a_wrong_catalog_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(CatalogError):
        cli.create_specialists(settings(monkeypatch, QA_CATALOGO_MODELOS="[{}]"))


def test_screens_use_vision_only_when_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    _, ocr_only = cli.create_screen_reader(settings(monkeypatch, QA_MODELO_VISION="v/cheap"))
    _, vision = cli.create_screen_reader(
        settings(monkeypatch, QA_MODELO_VISION="v/cheap", QA_PERMITIR_CAPTURAS="true")
    )
    _, no_model = cli.create_screen_reader(settings(monkeypatch, QA_PERMITIR_CAPTURAS="true"))

    assert isinstance(ocr_only, OcrDescriber)
    assert isinstance(vision, VisionDescriber) and vision.name == "vision:v/cheap"
    assert isinstance(no_model, OcrDescriber)
