"""RF-01 y RF-03: el paso de ingesta copia a data/ y es idempotente."""

import json
import shutil
from pathlib import Path

import pytest

from qa_stories import pipeline
from qa_stories.ingestion.base import (
    CONFERENCE_RECORD_FILE,
    FRAMES_FILE,
    TRANSCRIPT_FILE,
    VIDEO_FILE,
)
from qa_stories.ingestion.meet_models import ListTranscriptEntriesResponse
from qa_stories.ingestion.simulated import SimulatedSource

ARCHIVOS_JSON = {
    "conference_record.json",
    "participants.json",
    "recordings.json",
    "transcript_entries.json",
    "frames.json",
}


@pytest.fixture
def fixtures(tmp_path: Path, dir_sim_2611: Path) -> Path:
    """Copia editable de los fixtures, para simular cambios en la fuente."""
    destino = tmp_path / "fixtures"
    shutil.copytree(dir_sim_2611, destino / "sim-2611")
    return destino


@pytest.fixture
def dir_datos(tmp_path: Path) -> Path:
    return tmp_path / "datos"


def ingerir(fixtures: Path, dir_datos: Path) -> pipeline.ResultadoIngesta:
    """Ingiere sim-2611, que tiene una sola grabación, y devuelve su resultado."""
    llamada = pipeline.ingerir(SimulatedSource(fixtures), "sim-2611", dir_datos)
    assert len(llamada.reuniones) == 1
    return llamada.reuniones[0]


def test_primera_ingesta_deja_los_archivos_en_datos(fixtures: Path, dir_datos: Path) -> None:
    resultado = ingerir(fixtures, dir_datos)
    carpeta = dir_datos / "meetings" / "sim-2611"
    assert resultado.carpeta == carpeta
    assert set(resultado.archivos_escritos) == ARCHIVOS_JSON
    assert {p.name for p in carpeta.iterdir()} == ARCHIVOS_JSON | {"state.json"}


def test_la_copia_conserva_la_forma_de_la_api(fixtures: Path, dir_datos: Path) -> None:
    ingerir(fixtures, dir_datos)
    copia = (dir_datos / "meetings" / "sim-2611" / TRANSCRIPT_FILE).read_text(encoding="utf-8")
    assert '"transcriptEntries"' in copia  # camelCase, como Google
    original = ListTranscriptEntriesResponse.model_validate_json(
        (fixtures / "sim-2611" / TRANSCRIPT_FILE).read_text(encoding="utf-8")
    )
    assert ListTranscriptEntriesResponse.model_validate_json(copia) == original


def test_segunda_ingesta_no_cambia_nada(fixtures: Path, dir_datos: Path) -> None:
    ingerir(fixtures, dir_datos)
    carpeta = dir_datos / "meetings" / "sim-2611"
    antes = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in carpeta.iterdir()}

    resultado = ingerir(fixtures, dir_datos)

    assert resultado.sin_cambios
    despues = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in carpeta.iterdir()}
    assert despues == antes  # ni contenido ni fecha de modificación


def test_estado_registra_huellas_y_paso(fixtures: Path, dir_datos: Path) -> None:
    ingerir(fixtures, dir_datos)
    estado = pipeline.leer_estado(dir_datos / "meetings" / "sim-2611", "sim-2611")
    assert estado.meeting_id == "sim-2611"
    assert set(estado.archivos) == ARCHIVOS_JSON
    assert all(len(h) == 64 for h in estado.archivos.values())
    assert "ingesta" in estado.pasos


def test_cambio_en_la_fuente_se_reingiere(fixtures: Path, dir_datos: Path) -> None:
    ingerir(fixtures, dir_datos)
    ruta = fixtures / "sim-2611" / FRAMES_FILE
    frames = json.loads(ruta.read_text(encoding="utf-8"))
    frames[0]["description"] = "Descripción corregida"
    ruta.write_text(json.dumps(frames, ensure_ascii=False), encoding="utf-8")

    resultado = ingerir(fixtures, dir_datos)

    assert resultado.archivos_escritos == [FRAMES_FILE]


def test_archivo_borrado_en_datos_se_repone(fixtures: Path, dir_datos: Path) -> None:
    ingerir(fixtures, dir_datos)
    (dir_datos / "meetings" / "sim-2611" / CONFERENCE_RECORD_FILE).unlink()

    resultado = ingerir(fixtures, dir_datos)

    assert resultado.archivos_escritos == [CONFERENCE_RECORD_FILE]


def test_campos_desconocidos_de_la_api_se_conservan(fixtures: Path, dir_datos: Path) -> None:
    # RF-03: lo descargado se retiene completo, aunque no lo usemos todavía.
    ruta = fixtures / "sim-2611" / CONFERENCE_RECORD_FILE
    record = json.loads(ruta.read_text(encoding="utf-8"))
    record["campoNuevoDeGoogle"] = {"valor": 1}
    ruta.write_text(json.dumps(record), encoding="utf-8")

    ingerir(fixtures, dir_datos)

    copia = json.loads(
        (dir_datos / "meetings" / "sim-2611" / CONFERENCE_RECORD_FILE).read_text(encoding="utf-8")
    )
    assert copia["campoNuevoDeGoogle"] == {"valor": 1}


def test_sin_frames_en_la_fuente_no_se_escribe_frames(fixtures: Path, dir_datos: Path) -> None:
    (fixtures / "sim-2611" / FRAMES_FILE).unlink()
    resultado = ingerir(fixtures, dir_datos)
    assert FRAMES_FILE not in resultado.archivos_escritos


# --- Video opcional ---------------------------------------------------------------


def test_video_se_copia_una_sola_vez(fixtures: Path, dir_datos: Path) -> None:
    (fixtures / "sim-2611" / VIDEO_FILE).write_bytes(b"video falso")

    primera = ingerir(fixtures, dir_datos)
    segunda = ingerir(fixtures, dir_datos)

    assert VIDEO_FILE in primera.archivos_escritos
    assert segunda.sin_cambios
    copia = dir_datos / "meetings" / "sim-2611" / VIDEO_FILE
    assert copia.read_bytes() == b"video falso"
    assert not copia.with_name(VIDEO_FILE + ".tmp").exists()


def test_video_cambiado_se_vuelve_a_copiar(fixtures: Path, dir_datos: Path) -> None:
    video = fixtures / "sim-2611" / VIDEO_FILE
    video.write_bytes(b"version 1")
    ingerir(fixtures, dir_datos)
    video.write_bytes(b"version 2")

    resultado = ingerir(fixtures, dir_datos)

    assert resultado.archivos_escritos == [VIDEO_FILE]
    assert (dir_datos / "meetings" / "sim-2611" / VIDEO_FILE).read_bytes() == b"version 2"


def test_la_ingesta_no_escribe_en_los_fixtures(fixtures: Path, dir_datos: Path) -> None:
    antes = {p.name: p.read_bytes() for p in (fixtures / "sim-2611").iterdir()}
    ingerir(fixtures, dir_datos)
    despues = {p.name: p.read_bytes() for p in (fixtures / "sim-2611").iterdir()}
    assert despues == antes
