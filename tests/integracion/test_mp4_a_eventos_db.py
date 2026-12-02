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
from tests.unit.test_pipeline_transcribir import TranscriptorFalso
from tests.unit.test_web_videos import GRABADO, ID, NOMBRE, ServicioFalso, fuente, mp4

from qa_historias import pipeline
from qa_historias.persistencia.db import aplicar_migraciones, conectar
from qa_historias.preprocesamiento.audio import BloqueAudio, LimitesBloque

pytestmark = pytest.mark.db

LIMITES = LimitesBloque(max_segundos=600, max_bytes=20 * 1024 * 1024, solape_segundos=10)


def test_un_mp4_del_servicio_termina_en_la_tabla_eventos(
    conexion: psycopg.Connection[tuple[Any, ...]],
    url_pruebas: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def preparar_audio_falso(
        video: Path, carpeta_reunion: Path, limites: LimitesBloque
    ) -> list[BloqueAudio]:
        return [BloqueAudio(ruta=carpeta_reunion / "audio.ogg", inicio_s=0, fin_s=120)]

    monkeypatch.setattr(pipeline, "preparar_audio", preparar_audio_falso)
    datos = tmp_path / "datos"

    pipeline.ingerir(fuente(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 120)})), ID, datos)
    pipeline.preprocesar(
        ID, datos, ZoneInfo("America/Bogota"), transcriptor=TranscriptorFalso(), limites=LIMITES
    )
    escritura = conectar(url_pruebas)
    aplicar_migraciones(escritura)
    assert pipeline.registrar_eventos(ID, datos, escritura) == 2
    escritura.close()

    with psycopg.connect(url_pruebas) as lectura:
        filas = lectura.execute(
            "SELECT t::text, tipo, datos FROM eventos WHERE reunion_id = %s ORDER BY t", (ID,)
        ).fetchall()
        reunion = lectura.execute("SELECT fecha FROM reuniones WHERE id = %s", (ID,)).fetchone()
    assert [(t, tipo, d["hablante"], d["texto"]) for t, tipo, d in filas] == [
        ("00:00:02", "voz", "Desconocido", "La historia veinte."),
        ("00:01:05", "voz", "Desconocido", "El botón de pagar."),
    ]
    assert reunion is not None and str(reunion[0]) == "2026-11-26"
