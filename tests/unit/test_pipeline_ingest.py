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
def data_dir(tmp_path: Path) -> Path:
    return tmp_path / "datos"


def ingest(fixtures: Path, data_dir: Path) -> pipeline.IngestResult:
    """Ingiere sim-2611, que tiene una sola grabación, y devuelve su resultado."""
    call = pipeline.ingest(SimulatedSource(fixtures), "sim-2611", data_dir)
    assert len(call.meetings) == 1
    return call.meetings[0]


def test_primera_ingesta_deja_los_archivos_en_datos(fixtures: Path, data_dir: Path) -> None:
    result = ingest(fixtures, data_dir)
    folder = data_dir / "meetings" / "sim-2611"
    assert result.folder == folder
    assert set(result.files_written) == ARCHIVOS_JSON
    assert {p.name for p in folder.iterdir()} == ARCHIVOS_JSON | {"state.json"}


def test_la_copia_conserva_la_forma_de_la_api(fixtures: Path, data_dir: Path) -> None:
    ingest(fixtures, data_dir)
    copia = (data_dir / "meetings" / "sim-2611" / TRANSCRIPT_FILE).read_text(encoding="utf-8")
    assert '"transcriptEntries"' in copia  # camelCase, como Google
    original = ListTranscriptEntriesResponse.model_validate_json(
        (fixtures / "sim-2611" / TRANSCRIPT_FILE).read_text(encoding="utf-8")
    )
    assert ListTranscriptEntriesResponse.model_validate_json(copia) == original


def test_segunda_ingesta_no_cambia_nada(fixtures: Path, data_dir: Path) -> None:
    ingest(fixtures, data_dir)
    folder = data_dir / "meetings" / "sim-2611"
    antes = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.iterdir()}

    result = ingest(fixtures, data_dir)

    assert result.unchanged
    despues = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.iterdir()}
    assert despues == antes  # ni contenido ni fecha de modificación


def test_estado_registra_huellas_y_paso(fixtures: Path, data_dir: Path) -> None:
    ingest(fixtures, data_dir)
    state = pipeline.read_state(data_dir / "meetings" / "sim-2611", "sim-2611")
    assert state.meeting_id == "sim-2611"
    assert set(state.files) == ARCHIVOS_JSON
    assert all(len(h) == 64 for h in state.files.values())
    assert "ingesta" in state.steps


def test_cambio_en_la_fuente_se_reingiere(fixtures: Path, data_dir: Path) -> None:
    ingest(fixtures, data_dir)
    path = fixtures / "sim-2611" / FRAMES_FILE
    frames = json.loads(path.read_text(encoding="utf-8"))
    frames[0]["description"] = "Descripción corregida"
    path.write_text(json.dumps(frames, ensure_ascii=False), encoding="utf-8")

    result = ingest(fixtures, data_dir)

    assert result.files_written == [FRAMES_FILE]


def test_archivo_borrado_en_datos_se_repone(fixtures: Path, data_dir: Path) -> None:
    ingest(fixtures, data_dir)
    (data_dir / "meetings" / "sim-2611" / CONFERENCE_RECORD_FILE).unlink()

    result = ingest(fixtures, data_dir)

    assert result.files_written == [CONFERENCE_RECORD_FILE]


def test_campos_desconocidos_de_la_api_se_conservan(fixtures: Path, data_dir: Path) -> None:
    # RF-03: lo descargado se retiene completo, aunque no lo usemos todavía.
    path = fixtures / "sim-2611" / CONFERENCE_RECORD_FILE
    record = json.loads(path.read_text(encoding="utf-8"))
    record["campoNuevoDeGoogle"] = {"valor": 1}
    path.write_text(json.dumps(record), encoding="utf-8")

    ingest(fixtures, data_dir)

    copia = json.loads(
        (data_dir / "meetings" / "sim-2611" / CONFERENCE_RECORD_FILE).read_text(encoding="utf-8")
    )
    assert copia["campoNuevoDeGoogle"] == {"valor": 1}


def test_sin_frames_en_la_fuente_no_se_escribe_frames(fixtures: Path, data_dir: Path) -> None:
    (fixtures / "sim-2611" / FRAMES_FILE).unlink()
    result = ingest(fixtures, data_dir)
    assert FRAMES_FILE not in result.files_written


# --- Video opcional ---------------------------------------------------------------


def test_video_se_copia_una_sola_vez(fixtures: Path, data_dir: Path) -> None:
    (fixtures / "sim-2611" / VIDEO_FILE).write_bytes(b"video falso")

    primera = ingest(fixtures, data_dir)
    segunda = ingest(fixtures, data_dir)

    assert VIDEO_FILE in primera.files_written
    assert segunda.unchanged
    copia = data_dir / "meetings" / "sim-2611" / VIDEO_FILE
    assert copia.read_bytes() == b"video falso"
    assert not copia.with_name(VIDEO_FILE + ".tmp").exists()


def test_video_cambiado_se_vuelve_a_copiar(fixtures: Path, data_dir: Path) -> None:
    video = fixtures / "sim-2611" / VIDEO_FILE
    video.write_bytes(b"version 1")
    ingest(fixtures, data_dir)
    video.write_bytes(b"version 2")

    result = ingest(fixtures, data_dir)

    assert result.files_written == [VIDEO_FILE]
    assert (data_dir / "meetings" / "sim-2611" / VIDEO_FILE).read_bytes() == b"version 2"


def test_la_ingesta_no_escribe_en_los_fixtures(fixtures: Path, data_dir: Path) -> None:
    antes = {p.name: p.read_bytes() for p in (fixtures / "sim-2611").iterdir()}
    ingest(fixtures, data_dir)
    despues = {p.name: p.read_bytes() for p in (fixtures / "sim-2611").iterdir()}
    assert despues == antes
