"""Rule 2 extended: Azure DevOps IDs, meeting title and catalog (RF-08).

Real team meetings name stories as Azure DevOps work items ("User Story
172301"), often only in the recording title or on screen. These tests use a
small hand-made timeline, independent of the sim-2611 fixtures.
"""

import json
from datetime import date
from typing import Any

import pytest

from qa_stories.domain.models import (
    ScreenEvent,
    StoryRecord,
    Timeline,
    VoiceEvent,
    find_story_ids,
)
from qa_stories.domain.validation import id_evidence, validate_output


def timeline(title: str | None = None, *texts: str, visible: list[str] | None = None) -> Timeline:
    events: list[Any] = [
        VoiceEvent(t=f"00:00:{10 + i:02d}", speaker="Ana", text=text)
        for i, text in enumerate(texts)
    ]
    if visible is not None:
        events.append(
            ScreenEvent(
                t="00:00:05", frame="frames/000005.png", description="x", visible_ids=visible
            )
        )
    events.sort(key=lambda e: e.t)
    return Timeline(
        meeting_id="m", meeting_date=date(2026, 12, 2), meeting_title=title, events=events
    )


def record(story_id: str, confidence: float = 0.9) -> dict[str, Any]:
    return {
        "story_id": story_id,
        "title": "Ajustes de seguridad",
        "segments": [{"start": "00:00:10", "end": "00:00:11"}],
        "summary": "Se revisan los ajustes.",
        "expected_behavior": [],
        "test_cases": [],
        "edge_cases": [],
        "open_questions": [],
        "key_screenshots": [],
        "id_confidence": confidence,
        "confidence_reason": "porque sí",
    }


def validate(story_id: str, tl: Timeline, known: frozenset[str] = frozenset()) -> Any:
    output = {"stories": [record(story_id)], "unassigned": []}
    return validate_output(json.dumps(output), tl, known)


@pytest.mark.parametrize("story_id", ["172301", "HU-20", "123"])
def test_both_id_formats_are_valid(story_id: str) -> None:
    StoryRecord.model_validate(record(story_id))


@pytest.mark.parametrize("story_id", ["#172301", "User Story 172301", "12", "12345678", "hu-20"])
def test_ids_with_prefixes_or_wrong_length_are_rejected(story_id: str) -> None:
    result = validate(story_id, timeline("x", "algo"))
    assert result.valid == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Revisamos la User Story 172301 hoy", "voz"),
        ("la historia 172.301 ya está en preprod", "voz"),
        ("eran 1723010 filas", None),  # part of another number
        ("pasamos a otro tema", None),
    ],
)
def test_azure_devops_id_said_aloud(text: str, expected: str | None) -> None:
    assert id_evidence("172301", timeline(None, text)) == expected


def test_id_in_the_meeting_title_is_evidence() -> None:
    tl = timeline("Entrega User Story 172301 Ajustes de Securidad", "nadie dice el número")
    assert id_evidence("172301", tl) == "título"
    result = validate("172301", tl)
    assert [v.record.story_id for v in result.valid] == ["172301"]
    assert result.in_review == []


def test_id_seen_on_screen_is_evidence() -> None:
    assert id_evidence("172301", timeline(None, "algo", visible=["172301"])) == "pantalla"


def test_catalog_story_matched_by_topic_is_accepted_but_always_reviewed() -> None:
    tl = timeline(None, "seguimos con los ajustes de seguridad del login")

    result = validate("168719", tl, known=frozenset({"168719"}))

    assert [v.record.story_id for v in result.valid] == ["168719"]
    assert result.in_review == ["168719"]  # even with confidence 0.9


def test_id_with_no_evidence_and_not_in_catalog_is_rejected() -> None:
    result = validate("999999", timeline("Entrega User Story 172301", "algo"))
    assert result.valid == []
    assert "catálogo" in result.rejected[0].reasons[0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("¿Qué casos tiene la historia 172301?", ["172301"]),
        ("¿el límite es de 50000 filas?", []),  # a bare number is not a story
        ("Revisa la HU 7 y la user story 4521", ["4521", "HU-7"]),
    ],
)
def test_find_story_ids_needs_context(text: str, expected: list[str]) -> None:
    assert sorted(find_story_ids(text)) == sorted(expected)
