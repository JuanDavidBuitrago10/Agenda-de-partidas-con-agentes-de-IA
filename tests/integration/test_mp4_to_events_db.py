"""Recorrido completo de un MP4 hasta la tabla ``eventos`` (RF-06), contra Postgres real.

Video del servicio web-videos (falso, sin red) → ingesta → transcripción
(transcriptor falso, sin ffmpeg ni Whisper) → línea de tiempo → ``eventos``.
Se verifica desde otra conexión, en el esquema ``pruebas``.
"""

from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import psycopg
import pytest
from tests.unit.test_pipeline_transcribe import TranscriptorFalso
from tests.unit.test_web_videos import GRABADO, NOMBRE, ServicioFalso, mp4, source

from qa_stories import pipeline
from qa_stories.persistence.db import apply_migrations, connect
from qa_stories.preprocessing.audio import AudioBlock, BlockLimits

pytestmark = pytest.mark.db

LIMITES = BlockLimits(max_seconds=600, max_bytes=20 * 1024 * 1024, overlap_seconds=10)


def test_un_mp4_del_servicio_termina_en_la_tabla_eventos(
    connection: psycopg.Connection[tuple[Any, ...]],
    url_pruebas: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def preparar_audio_falso(
        video: Path, meeting_folder: Path, limits: BlockLimits
    ) -> list[AudioBlock]:
        return [AudioBlock(path=meeting_folder / "audio.ogg", start_s=0, end_s=120)]

    monkeypatch.setattr(pipeline, "prepare_audio", preparar_audio_falso)
    data = tmp_path / "datos"

    videos = source(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 120)}))
    ID = videos.resolve(NOMBRE)
    pipeline.ingest(videos, ID, data)
    pipeline.preprocess(
        ID, data, ZoneInfo("America/Bogota"), transcriber=TranscriptorFalso(), limits=LIMITES
    )
    escritura = connect(url_pruebas)
    apply_migrations(escritura)
    assert pipeline.register_events(ID, data, escritura) == 2
    escritura.close()

    with psycopg.connect(url_pruebas) as lectura:
        filas = lectura.execute(
            "SELECT t::text, type, data FROM events WHERE meeting_id = %s ORDER BY t", (ID,)
        ).fetchall()
        meeting = lectura.execute(
            "SELECT meeting_date FROM meetings WHERE id = %s", (ID,)
        ).fetchone()
    assert [(t, kind, d["speaker"], d["text"]) for t, kind, d in filas] == [
        ("00:00:02", "voice", "Desconocido", "La historia veinte."),
        ("00:01:05", "voice", "Desconocido", "El botón de pagar."),
    ]
    assert meeting is not None and str(meeting[0]) == "2026-11-26"
