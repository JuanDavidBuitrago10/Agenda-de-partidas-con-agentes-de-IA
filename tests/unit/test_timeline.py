"""RF-06: línea de tiempo. Función pura, sin disco."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from qa_stories.domain.models import (
    TIME_PATTERN,
    ScreenEvent,
    VoiceEvent,
    seconds_to_time,
    time_to_seconds,
)
from qa_stories.ingestion.base import RawMeeting, read_meeting_folder
from qa_stories.ingestion.meet_models import ListRecordingsResponse, Recording
from qa_stories.preprocessing.timeline import (
    UNKNOWN_SPEAKER,
    InvalidTimeline,
    build_timeline,
    offset,
)

UTC_ZONA = ZoneInfo("UTC")
INICIO = datetime(2026, 11, 26, 15, 0, 0, tzinfo=UTC)


@pytest.fixture
def meeting(dir_sim_2611: Path) -> RawMeeting:
    return read_meeting_folder(dir_sim_2611)


def linea_sim(meeting: RawMeeting, tz: ZoneInfo = UTC_ZONA) -> Any:
    assert meeting.frames is not None
    return build_timeline("sim-2611", meeting, meeting.frames, tz)


def con_grabacion(meeting: RawMeeting, **updates: Any) -> RawMeeting:
    recording = meeting.recordings.recordings[0].model_copy(update=updates)
    return meeting.model_copy(update={"recordings": ListRecordingsResponse(recordings=[recording])})


# --- Conversión de tiempos ---------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "00:00:00"),
        (59, "00:00:59"),
        (545, "00:09:05"),
        (3600, "01:00:00"),
        (359999, "99:59:59"),
    ],
)
def test_ida_y_vuelta_de_tiempos(seconds: int, text: str) -> None:
    assert seconds_to_time(seconds) == text
    assert time_to_seconds(text) == seconds


@pytest.mark.parametrize("seconds", [-1, 360000])
def test_tiempos_fuera_de_rango(seconds: int) -> None:
    with pytest.raises(ValueError):
        seconds_to_time(seconds)


def test_desplazamiento_trunca_los_segundos() -> None:
    instant = INICIO + timedelta(minutes=9, seconds=5, milliseconds=900)
    assert offset(instant, INICIO) == "00:09:05"


def test_desplazamiento_anterior_al_inicio_falla() -> None:
    with pytest.raises(InvalidTimeline):
        offset(INICIO - timedelta(seconds=1), INICIO)


# --- Criterio de la fase 2 y de RF-06 ------------------------------------------------


def test_sim_2611_tiene_40_eventos_ordenados(meeting: RawMeeting) -> None:
    timeline = linea_sim(meeting)
    assert len(timeline.events) == 40
    seconds = [time_to_seconds(e.t) for e in timeline.events]
    assert seconds == sorted(seconds)


def test_cada_evento_tiene_t_y_tipo(meeting: RawMeeting) -> None:
    import re

    for event in linea_sim(meeting).events:
        assert re.fullmatch(TIME_PATTERN, event.t)
        assert event.type in {"voice", "screen"}


def test_voz_traducida_con_nombres_y_tiempos_relativos(meeting: RawMeeting) -> None:
    voices = [e for e in linea_sim(meeting).events if isinstance(e, VoiceEvent)]
    assert len(voices) == 30
    assert (voices[0].t, voices[0].speaker) == ("00:00:15", "Laura")
    vuelta = next(v for v in voices if v.t == "00:09:05")
    assert vuelta.speaker == "Laura"
    assert "recuperar contraseña" in vuelta.text
    assert {v.speaker for v in voices} == {"Laura", "Andrés", "Camila"}


def test_pantalla_se_conserva_tal_cual(meeting: RawMeeting) -> None:
    pantallas = [e for e in linea_sim(meeting).events if isinstance(e, ScreenEvent)]
    assert meeting.frames == pantallas


def test_reunion_id_y_fecha(meeting: RawMeeting) -> None:
    timeline = linea_sim(meeting)
    assert timeline.meeting_id == "sim-2611"
    assert timeline.meeting_date == date(2026, 11, 26)


# --- Reglas de tiempo -----------------------------------------------------------------


def test_entrada_anterior_a_la_grabacion_falla(meeting: RawMeeting) -> None:
    # La grabación empezó 2 minutos después de la llamada y el transcript no se
    # filtró: la entrada de 00:00:15 quedaría con tiempo negativo.
    # dividir_por_grabacion la habría excluido; aquí se exige coherencia.
    tarde = con_grabacion(meeting, start_time=INICIO + timedelta(minutes=2))
    with pytest.raises(InvalidTimeline, match="anterior al inicio"):
        build_timeline("x", tarde, [], UTC_ZONA)


def test_tiempos_relativos_con_transcript_filtrado(meeting: RawMeeting) -> None:
    start = INICIO + timedelta(minutes=10)
    entries = [e for e in meeting.transcript_entries.transcript_entries if e.start_time >= start]
    segunda = con_grabacion(meeting, start_time=start).model_copy(
        update={
            "transcript_entries": meeting.transcript_entries.model_copy(
                update={"transcript_entries": entries}
            )
        }
    )
    timeline = build_timeline("x-rec-2", segunda, [], UTC_ZONA)
    # "Ahora la HU-21" es 00:10:20 de la llamada → 00:00:20 del segundo video.
    assert timeline.events[0].t == "00:00:20"


def test_pantalla_antes_que_voz_en_el_mismo_segundo(meeting: RawMeeting) -> None:
    screen = ScreenEvent(t="00:00:15", frame="f.png", description="Pantalla inicial")
    timeline = build_timeline("x", meeting, [screen], UTC_ZONA)
    assert [e.type for e in timeline.events[:2]] == ["screen", "voice"]


def test_participante_desconocido(meeting: RawMeeting) -> None:
    sin_participantes = meeting.model_copy(
        update={"participants": meeting.participants.model_copy(update={"participants": []})}
    )
    timeline = build_timeline("x", sin_participantes, [], UTC_ZONA)
    assert all(isinstance(e, VoiceEvent) and e.speaker == UNKNOWN_SPEAKER for e in timeline.events)


def test_fecha_segun_zona_horaria(meeting: RawMeeting) -> None:
    # 02:00 UTC del 27 son las 21:00 del 26 en Bogotá.
    noche = datetime(2026, 11, 27, 2, 0, 0, tzinfo=UTC)
    tarde = con_grabacion(meeting, start_time=noche).model_copy(
        update={
            "transcript_entries": meeting.transcript_entries.model_copy(
                update={"transcript_entries": []}
            )
        }
    )
    assert build_timeline("x", tarde, [], UTC_ZONA).meeting_date == date(2026, 11, 27)
    bogota = ZoneInfo("America/Bogota")
    assert build_timeline("x", tarde, [], bogota).meeting_date == date(2026, 11, 26)


def test_exige_exactamente_una_grabacion(meeting: RawMeeting) -> None:
    recording: Recording = meeting.recordings.recordings[0]
    dos = meeting.model_copy(
        update={"recordings": ListRecordingsResponse(recordings=[recording, recording])}
    )
    with pytest.raises(InvalidTimeline, match="una grabación"):
        build_timeline("x", dos, [], UTC_ZONA)


def test_voz_transcrita_reemplaza_al_transcript_de_meet(meeting: RawMeeting) -> None:
    assert meeting.frames is not None
    voice = [VoiceEvent(t="00:00:07", speaker=UNKNOWN_SPEAKER, text="Hola")]

    timeline = build_timeline("x", meeting, meeting.frames, UTC_ZONA, voice)

    voices = [e for e in timeline.events if e.type == "voice"]
    assert voices == voice
    assert len(timeline.events) == 1 + len(meeting.frames)
    assert [e.t for e in timeline.events] == sorted(e.t for e in timeline.events)


def test_web_videos_title_comes_from_the_file_name(meeting: RawMeeting) -> None:
    from qa_stories.preprocessing.timeline import meeting_title

    record = meeting.record.model_copy(
        update={"space": "web-videos/Entrega User Story 172301_ Ajustes - Recording.mp4"}
    )
    assert meeting_title(meeting.model_copy(update={"record": record})) == (
        "Entrega User Story 172301  Ajustes - Recording"
    )
    assert meeting_title(meeting) is None  # a Meet space is not a title
