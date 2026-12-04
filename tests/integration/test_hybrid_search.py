"""Phase 4: hybrid search (meaning + exact words) and the "see the moment" read."""

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import psycopg
import pytest
from langchain_core.messages import ToolMessage
from tests.unit.fake_embeddings import FakeEmbeddings

from qa_stories.agents.qa_tools import create_tools
from qa_stories.persistence import repositories

pytestmark = pytest.mark.db

DbConnection = psycopg.Connection[tuple[Any, ...]]
EMBEDDINGS = FakeEmbeddings()


def search(connection: DbConnection, vector_of: str, **options: Any) -> list[Any]:
    return repositories.search(
        connection, EMBEDDINGS.generate_query(vector_of), EMBEDDINGS.model, **options
    )


@pytest.fixture
def db(connection: DbConnection, base_con_sim_2611: Path) -> DbConnection:
    return connection


# --- Hybrid search -------------------------------------------------------------------------


def test_exact_words_find_the_chunk_even_when_the_meaning_misses(db: DbConnection) -> None:
    # The vector points elsewhere on purpose: only the exact list can find "Figma".
    found = search(db, "vigencia del enlace por correo", text="Figma", limit=3)

    assert "Figma" in found[0].text
    assert "exact" in found[0].matched_by


def test_a_chunk_found_by_both_lists_ranks_first(db: DbConnection) -> None:
    found = search(db, "Figma pantalla de inicio de sesión", text="Figma", limit=5)

    assert found[0].matched_by == ["semantic", "exact"]
    assert "Figma" in found[0].text


def test_trigrams_match_a_misread_identifier(db: DbConnection) -> None:
    # OCR often drops or swaps a letter; full text would need the exact token.
    found = search(db, "algo sin relación", text="Exportr", limit=3, fragment_type="screen")

    assert any("Exportar" in f.text and "exact" in f.matched_by for f in found)


def test_without_text_only_meaning_is_used(db: DbConnection) -> None:
    found = search(db, "Figma", limit=4)

    assert found and all(f.matched_by == ["semantic"] for f in found)


def test_filters_apply_to_the_exact_list_too(db: DbConnection) -> None:
    found = search(db, "Figma", text="Figma", fragment_type="voice", limit=20)

    assert all(f.type == "voice" for f in found)


def test_text_with_quotes_and_symbols_is_safe(db: DbConnection) -> None:
    # Websearch syntax never raises on user text, and the value goes as a parameter.
    found = search(db, "x", text='"GET /Itinerary/{id}" OR 1=1; DROP TABLE chunks; --', limit=3)

    assert isinstance(found, list)
    assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] > 0  # type: ignore[index]


# --- See the moment ------------------------------------------------------------------------


def test_moment_brings_what_was_said_and_the_screen_already_showing(db: DbConnection) -> None:
    events = repositories.get_moment(db, "sim-2611", 70, 140)

    times = [e.t for e in events]
    assert times == sorted(times)
    # The screen that appeared at 01:05 is still visible at 01:10.
    assert events[0].type == "screen" and events[0].t == "00:01:05"
    assert "Recuperar contraseña" in (events[0].description or "")
    assert all("00:01:10" <= e.t <= "00:02:20" for e in events[1:])
    assert any(e.type == "voice" and e.speaker and e.text for e in events)


def test_moment_of_an_unknown_meeting_is_empty(db: DbConnection) -> None:
    assert repositories.get_moment(db, "no-existe", 0, 600) == []


def test_see_moment_tool(db: DbConnection) -> None:
    tools = {t.name: t for t in create_tools(lambda: nullcontext(db), EMBEDDINGS)}
    call = {"meeting_id": "sim-2611", "minute": "00:01:30", "seconds_before": 20}

    message = tools["ver_momento"].invoke(
        {"type": "tool_call", "name": "ver_momento", "args": call, "id": "1"}
    )

    assert isinstance(message, ToolMessage)
    data = json.loads(str(message.content))
    assert data[0]["type"] == "screen"
    assert message.artifact.results == len(data)


def test_see_moment_tool_says_when_there_is_nothing(db: DbConnection) -> None:
    tools = {t.name: t for t in create_tools(lambda: nullcontext(db), EMBEDDINGS)}
    call = {"meeting_id": "no-existe", "minute": "00:01:30"}

    message = tools["ver_momento"].invoke(
        {"type": "tool_call", "name": "ver_momento", "args": call, "id": "1"}
    )

    data = json.loads(str(message.content))
    assert data["eventos"] == [] and "no existe" in data["note"]
    assert message.artifact.results == 0
