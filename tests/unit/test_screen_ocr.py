"""Shared-screen OCR (preprocessing/screen_ocr.py): pure rules, without real OCR."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from qa_stories.domain.models import ScreenEvent, find_story_ids
from qa_stories.preprocessing.frames import ExtractedFrame
from qa_stories.preprocessing.screen_ocr import (
    MAX_DESCRIPTION,
    OcrDescriber,
    cap_lines,
    describe_lines,
    drop_recurring_lines,
    group_rows,
    pick_scenes,
    redact,
    rows_changed,
)
from qa_stories.preprocessing.speakers import OcrModel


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


def test_description_keeps_every_content_row_in_order_with_secrets_hidden() -> None:
    # A real meeting showed acceptance criteria and an endpoint list; keeping
    # only titles and story lines made the QA agent say they were never shown.
    lines = [
        "Acceptance Criteria",
        "CRITERIO 16: Sincronización por DataSync de una reserva",
        "POST /ItineraryDataSync/Start",
        "SELECT * FROM TravelItineraries WHERE pwd=secreto1",
    ]

    description = describe_lines(lines)

    assert description.split("\n") == [
        "Acceptance Criteria",
        "CRITERIO 16: Sincronización por DataSync de una reserva",
        "POST /ItineraryDataSync/Start",
        "SELECT * FROM TravelItineraries WHERE pwd=***",
    ]


@pytest.mark.parametrize(
    "row",
    [
        "25°C POR 13:40",  # taskbar weather and clock
        "Pred. nublado o PTB 02/12/2026",  # taskbar date
        "B I U A a AA </> @ # 8 A",  # editor toolbar
        "*",
    ],
)
def test_description_drops_interface_rows(row: str) -> None:
    assert describe_lines(["Acceptance Criteria", row]) == "Acceptance Criteria"


def test_description_is_capped_between_rows() -> None:
    lines = [f"Criterio {i}: " + "x" * 90 for i in range(100)]

    description = describe_lines(lines)

    assert len(description) <= MAX_DESCRIPTION
    assert all(row in lines for row in description.split("\n"))  # no row cut in half


def test_cap_cuts_a_single_row_longer_than_the_limit() -> None:
    assert cap_lines(["a" * 50], limit=10) == "a" * 10


def _box(x: float, top: float, bottom: float, text: str, score: float = 1.0) -> list[object]:
    corners = [[x, top], [x + 50, top], [x + 50, bottom], [x, bottom]]
    return [corners, text, score]


def test_rows_join_boxes_at_the_same_height_left_to_right() -> None:
    # Real case: the "POST" badge sits a few pixels lower than its path, and
    # the description below it overlaps the path's box.
    result = [
        _box(205, 604, 626, "/ItineraryDataSync"),
        _box(205, 619, 638, "Transforma en una lista de ItinerarySummarySnapshotMsg"),
        _box(147, 611, 629, "POST"),
        _box(152, 288, 310, "GET"),
        _box(207, 291, 311, "/Itinerary/GetUpcommingTrip"),
    ]

    assert group_rows(result) == [
        "GET /Itinerary/GetUpcommingTrip",
        "POST /ItineraryDataSync",
        "Transforma en una lista de ItinerarySummarySnapshotMsg",
    ]


def test_rows_skip_low_confidence_boxes() -> None:
    result = [_box(10, 0, 20, "GET"), _box(70, 0, 20, "ren e e nn rre", score=0.32)]
    assert group_rows(result) == ["GET"]


class _FakeOcr:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    def __call__(self, image: str, **kwargs: object) -> tuple[list[object], None]:
        self.kwargs = kwargs
        return [_box(0, 0, 20, "User Story 172301"), _box(0, 40, 60, "Acceptance Criteria")], None


def test_describer_reads_without_the_angle_classifier(tmp_path: Path) -> None:
    # The classifier flipped long rows by 180° and they came out as noise.
    describer = OcrDescriber(OcrModel(recognizer=tmp_path / "r", dictionary=tmp_path / "d"))
    fake = _FakeOcr()
    describer._ocr = fake  # type: ignore[assignment]

    event = describer.describe(ExtractedFrame(t="00:35:14", frame="f.png"), tmp_path)

    assert fake.kwargs == {"use_cls": False}
    assert event.description == "User Story 172301\nAcceptance Criteria"
    assert event.visible_ids == ["172301"]


def _event(t: str, *rows: str) -> ScreenEvent:
    return ScreenEvent(t=t, frame=f"{t}.png", description="\n".join(rows))


BOOKMARKS = "Claude Amazon VEX Amazon Netactica Dashboard Netsuite Commander Medium"


def test_recurring_rows_are_dropped_even_when_read_slightly_differently() -> None:
    events = [
        _event(
            f"00:00:{i:02d}",
            # Real OCR variations: a doubled letter, an icon read as "8".
            BOOKMARKS
            if i % 2
            else BOOKMARKS.replace("Medium", "MMedium").replace(" VEX", " 8 VEX"),
            # Alike except for the number: different rows, all kept.
            f"Contenido propio de la pantalla {i}",
        )
        for i in range(10)
    ]

    cleaned = drop_recurring_lines(events)

    assert [e.description for e in cleaned] == [
        f"Contenido propio de la pantalla {i}" for i in range(10)
    ]


def test_short_rows_with_different_numbers_are_different_rows() -> None:
    # Each criterion is on one screen; read as "the same row", all 20 would go.
    events = [_event(f"00:00:{i:02d}", f"Criterio {i + 1}: validar el login") for i in range(20)]

    assert drop_recurring_lines(events) == events


def test_recurring_rows_with_a_story_id_are_kept() -> None:
    events = [_event(f"00:00:{i:02d}", "User Story 172301 Ajustes", f"fila {i}") for i in range(10)]

    assert drop_recurring_lines(events) == events


def test_recurring_rows_are_kept_in_a_short_meeting() -> None:
    # With few screens, a row on all of them is likely the content discussed.
    events = [_event(f"00:00:0{i}", "Acceptance Criteria", f"fila {i}") for i in range(3)]

    assert drop_recurring_lines(events) == events


def test_a_screen_left_with_no_rows_says_so() -> None:
    events = [_event(f"00:00:{i:02d}", BOOKMARKS) for i in range(10)]

    assert {e.description for e in drop_recurring_lines(events)} == {"Pantalla sin texto legible"}


def _frames(*values: int) -> list[tuple[float, np.ndarray]]:
    return [(i * 2.0, np.full((24, 32), v, np.uint8)) for i, v in enumerate(values)]


def test_pick_scenes_keeps_a_screen_once_it_settles() -> None:
    # 0 0 (screen A) · 255 (transition) · 120 120 (screen B, settled) · 120
    seconds = pick_scenes(iter(_frames(0, 0, 255, 120, 120, 120, 120, 120)))
    assert seconds == [0.0, 6.0]  # when screen B appeared


def test_pick_scenes_ignores_a_static_screen() -> None:
    assert pick_scenes(iter(_frames(*([50] * 20)))) == [0.0]


# --- Text pages and scrolling ------------------------------------------------------------


def _page(offset: int, height: int = 120, letterbox: int = 20) -> np.ndarray:
    """White page with thin dark "text" rows every 6 px, scrolled ``offset`` px up,
    between black letterbox bands, like a work item in a Meet recording."""
    image = np.full((height, 80), 245, np.uint8)
    for y in range(letterbox, height - letterbox):
        if (y + offset) % 6 == 0:
            start = 10 + (y + offset) % 13
            image[y, start : start + 12] = 40  # short words, mostly white page
    image[:letterbox] = 0
    image[height - letterbox :] = 0
    return image


def test_rows_changed_tells_a_scroll_from_a_blinking_cursor() -> None:
    still = _page(0)
    cursor = still.copy()
    cursor[50, 70] = 0  # one pixel blinking
    assert rows_changed(still, cursor) == 0
    assert rows_changed(still, _page(3)) > 0.25
    # A few pixels per row barely move the global share: why rows are measured.
    from qa_stories.preprocessing.screen_ocr import _share

    assert _share(still, _page(3)) < 0.06


def test_a_slow_scroll_leaves_frames_while_it_moves() -> None:
    # 40 s scrolling 3 px every 2 s, then still: the old rule kept only the start
    # and the end, losing everything scrolled past in between.
    samples = [(i * 2.0, _page(3 * i)) for i in range(20)]
    samples += [(40.0 + i * 2.0, _page(57)) for i in range(4)]

    seconds = pick_scenes(iter(samples))

    moving = [s for s in seconds if 0 < s < 40]
    assert len(moving) >= 3
    assert all(b - a >= 6 for a, b in pairwise(seconds))  # never a burst of frames


def test_a_still_text_page_is_kept_once() -> None:
    samples = [(i * 2.0, _page(0)) for i in range(15)]
    assert pick_scenes(iter(samples)) == [0.0]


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
