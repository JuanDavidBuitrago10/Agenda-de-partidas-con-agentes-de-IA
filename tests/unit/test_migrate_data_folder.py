"""scripts/migrate_data_folder.py: old Spanish data folder -> new English one.

The old files are written by hand in the pre-rename format, so these tests do
not depend on old code. The end-to-end check against a folder produced by the
old pipeline was done once when writing the script (byte-identical output).
"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from qa_stories.domain.models import Timeline
from qa_stories.pipeline import MeetingState, StructuringResult, Transcription

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "migrate_data_folder.py"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("migrate_data_folder", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD_TIMELINE = {
    "reunion_id": "r1",
    "fecha": "2026-11-26",
    "eventos": [
        {"t": "00:00:15", "tipo": "voz", "hablante": "Laura", "texto": "Vemos la 20."},
        {
            "t": "00:00:50",
            "tipo": "pantalla",
            "frame": "frames/r1/0050.png",
            "descripcion": "Jira",
            "ids_visibles": ["HU-20"],
        },
    ],
}
OLD_RECORD = {
    "historia_id": "HU-20",
    "titulo": "Login",
    "segmentos": [{"inicio": "00:00:15", "fin": "00:00:50"}],
    "resumen": "Login con Google.",
    "comportamiento_esperado": ["Botón visible"],
    "casos_de_prueba": [{"descripcion": "Cancelar", "minuto": "00:00:15"}],
    "casos_borde": [],
    "preguntas_abiertas": [],
    "capturas_clave": ["frames/r1/0050.png"],
    "confianza_id": 0.9,
    "motivo_confianza": "Se dice.",
}
OLD_STRUCTURE = {
    "reunion_id": "r1",
    "validacion": {
        "validos": [{"registro": OLD_RECORD, "revision": False}],
        "sin_asignar": [{"inicio": "00:01:00", "fin": "00:02:00", "motivo": "Charla"}],
        "rechazados": [
            {"seccion": "historias", "indice": 1, "historia_id": "HU-9", "motivos": ["no se dice"]}
        ],
    },
    "intentos": 1,
    "consumo": [
        {"agente": "estructurador", "modelo": "m", "tokens_entrada": 10, "tokens_salida": 5}
    ],
}
OLD_TRANSCRIPTION = {
    "huella_video": "abc",
    "modelo": "small",
    "eventos": [{"t": "00:00:02", "tipo": "voz", "hablante": "Desconocido", "texto": "Hola"}],
}
OLD_STATE = {
    "reunion_id": "r1",
    "archivos": {
        "conference_record.json": "meet-hash",
        "linea_tiempo.json": "old-hash",
        "video.mp4": "video-fingerprint",
    },
    "pasos": {"ingesta": "2026-12-01T10:00:00Z"},
}


def _old_folder(root: Path) -> Path:
    folder = root / "datos" / "reuniones" / "r1"
    folder.mkdir(parents=True)
    files = {
        "linea_tiempo.json": OLD_TIMELINE,
        "estructura.json": OLD_STRUCTURE,
        "transcripcion.json": OLD_TRANSCRIPTION,
        "estado.json": OLD_STATE,
        "frames.json": [OLD_TIMELINE["eventos"][1]],
        "conference_record.json": {"name": "conferenceRecords/r1"},
    }
    for name, content in files.items():
        (folder / name).write_text(json.dumps(content), encoding="utf-8")
    (folder / "video.mp4").write_bytes(b"mp4")
    return root / "datos"


def test_converts_every_file_to_the_new_names_and_keys(script: ModuleType, tmp_path: Path) -> None:
    source = _old_folder(tmp_path)

    assert script.migrate(source, tmp_path / "data", force=False) == 0

    new = tmp_path / "data" / "meetings" / "r1"
    assert sorted(p.name for p in new.iterdir()) == [
        "conference_record.json",
        "frames.json",
        "state.json",
        "structure.json",
        "timeline.json",
        "transcription.json",
        "video.mp4",
    ]
    timeline = Timeline.model_validate_json((new / "timeline.json").read_text())
    assert [e.type for e in timeline.events] == ["voice", "screen"]
    structure = StructuringResult.model_validate_json((new / "structure.json").read_text())
    assert structure.validation.valid[0].record.test_cases[0].minute == "00:00:15"
    assert structure.validation.rejected[0].section == "stories"
    assert structure.usage[0].agent == "structurer"
    transcription = Transcription.model_validate_json((new / "transcription.json").read_text())
    assert transcription.events[0].speaker == "Desconocido"


def test_state_keeps_meet_and_video_fingerprints_and_updates_converted_ones(
    script: ModuleType, tmp_path: Path
) -> None:
    script.migrate(_old_folder(tmp_path), tmp_path / "data", force=False)

    new = tmp_path / "data" / "meetings" / "r1"
    state = MeetingState.model_validate_json((new / "state.json").read_text())
    assert state.files["conference_record.json"] == "meet-hash"
    assert state.files["video.mp4"] == "video-fingerprint"
    assert state.files["timeline.json"] == script._sha256((new / "timeline.json").read_bytes())
    assert "linea_tiempo.json" not in state.files


def test_old_folder_is_left_untouched(script: ModuleType, tmp_path: Path) -> None:
    source = _old_folder(tmp_path)
    before = {p.name: p.read_bytes() for p in (source / "reuniones" / "r1").iterdir()}

    script.migrate(source, tmp_path / "data", force=False)

    assert {p.name: p.read_bytes() for p in (source / "reuniones" / "r1").iterdir()} == before


def test_existing_meeting_is_skipped_without_force(script: ModuleType, tmp_path: Path) -> None:
    source = _old_folder(tmp_path)
    existing = tmp_path / "data" / "meetings" / "r1"
    existing.mkdir(parents=True)
    (existing / "mine.txt").write_text("no tocar")

    script.migrate(source, tmp_path / "data", force=False)

    assert [p.name for p in existing.iterdir()] == ["mine.txt"]


def test_invalid_old_file_is_reported_and_nothing_is_written(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _old_folder(tmp_path)
    (source / "reuniones" / "r1" / "linea_tiempo.json").write_text('{"reunion_id": "r1"}')

    assert script.migrate(source, tmp_path / "data", force=False) == 1

    assert not (tmp_path / "data" / "meetings" / "r1").exists()
    assert "r1" in capsys.readouterr().err


def test_already_english_input_passes_through(script: ModuleType) -> None:
    timeline = script.convert_timeline(OLD_TIMELINE)
    again = script.convert_timeline(json.loads(timeline.model_dump_json()))
    assert again == timeline
