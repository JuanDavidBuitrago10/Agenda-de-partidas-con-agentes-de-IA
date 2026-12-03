"""Shared-screen OCR (preprocessing/screen_ocr.py): pure rules, without real OCR."""

import numpy as np
import pytest

from qa_stories.domain.models import find_story_ids
from qa_stories.preprocessing.screen_ocr import (
    describe_lines,
    pick_scenes,
    redact,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("User Story 172301 Ajustes de Securidad", ["172301"]),
        ("Pull request 8805 · #172301 feat/security", ["172301"]),
        ("Historia de usuario 4521: login", ["4521"]),
        ("Jira: HU-20 Login con Google", ["HU-20"]),
        ("hu 7 y HU-7 otra vez", ["HU-7"]),
        ("Incidencia 169371 (PROD) y PR #8805", []),  # not stories; PR ids are short
        ("Hora 13:06 02/12/2026", []),
    ],
)
def test_find_story_ids(text: str, expected: list[str]) -> None:
    assert find_story_ids(text) == expected


def test_redact_hides_secret_values() -> None:
    text = "url?pwd=J7rTaSnxVux&callingService=Itinerary · password: hunter22 · token abc123def"
    assert redact(text) == "url?pwd=***&callingService=Itinerary · password: *** · token ***"


def test_description_keeps_titles_and_story_lines_only() -> None:
    lines = [
        "Meet - Entrega User Story 172301",
        "Swagger UI",
        "preprod.netactica.com/NetCoreApi",
        "SELECT * FROM TravelItineraries WHERE pwd=secreto1",
        "Validar criterio 16 de la User Story 172301",
        "contenido sin interés",
    ]

    description = describe_lines(lines)

    assert "Swagger UI" in description
    assert "Validar criterio 16" in description
    assert "TravelItineraries" not in description
    assert "contenido sin interés" not in description


def _frames(*values: int) -> list[tuple[float, np.ndarray]]:
    return [(i * 2.0, np.full((24, 32), v, np.uint8)) for i, v in enumerate(values)]


def test_pick_scenes_keeps_a_screen_once_it_settles() -> None:
    # 0 0 (screen A) · 255 (transition) · 120 120 (screen B, settled) · 120
    seconds = pick_scenes(iter(_frames(0, 0, 255, 120, 120, 120, 120, 120)))
    assert seconds == [0.0, 6.0]  # when screen B appeared


def test_pick_scenes_ignores_a_static_screen() -> None:
    assert pick_scenes(iter(_frames(*([50] * 20)))) == [0.0]


def test_description_skips_the_tab_strip_and_hides_emails() -> None:
    lines = [
        "M Inbox(3,297) - gzago@empresa.com × Meet - Entrega User Story 172301 × Swagger ×",
        "Pull request 8805 · revisión de seguridad",
        "Contacto: ana.perez@empresa.com",
    ]

    description = describe_lines(lines)

    assert "Inbox" not in description
    assert "Pull request 8805" in description
    assert "ana.perez" not in description and "***@***" in description


def test_truncated_ids_are_dropped_when_the_full_one_is_seen() -> None:
    from qa_stories.domain.models import ScreenEvent
    from qa_stories.preprocessing.screen_ocr import drop_truncated_ids

    events = [
        ScreenEvent(t="00:00:10", frame="a.png", description="x", visible_ids=["172301"]),
        ScreenEvent(t="00:00:20", frame="b.png", description="x", visible_ids=["17230", "HU-7"]),
    ]

    cleaned = drop_truncated_ids(events)

    assert [e.visible_ids for e in cleaned] == [["172301"], ["HU-7"]]
