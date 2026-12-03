"""Converts a local data folder from the Spanish-named layout to the English one.

Before the "code in English" change, each meeting lived in
``datos/reuniones/<id>/`` with Spanish file names and JSON keys
(``linea_tiempo.json``, ``{"hablante": ...}``). Now it lives in
``data/meetings/<id>/`` with English names (``timeline.json``,
``{"speaker": ...}``). This script rewrites the old folder into the new one so
nobody has to run ``qa estructurar`` again (which spends tokens).

Decisions:

- **The old folder is never modified or deleted.** The new one is written
  next to it; the person deletes the old one by hand once happy.
- **Converted files go through the project's own models** (Timeline,
  StructuringResult...) and are written exactly as the pipeline writes them.
  A file that does not validate is reported and skipped, never half-written.
  Because the bytes match, ``qa preprocesar`` sees the result as unchanged.
- **Large files (videos, audio) are hard-linked**, not copied: no extra disk
  space. If the filesystem does not support it, they are copied.
- Files from the Meet API (``conference_record.json``...) were already in
  English and are copied as they are, keeping their fingerprints in
  ``state.json`` valid.

Usage::

    uv run python scripts/migrate_data_folder.py            # datos/ -> data/
    uv run python scripts/migrate_data_folder.py --origen viejo --destino data
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError

from qa_stories.domain.models import ScreenEvent, Timeline
from qa_stories.pipeline import (
    STATE_FILE,
    STRUCTURE_FILE,
    TIMELINE_FILE,
    TRANSCRIPTION_FILE,
    MeetingState,
    StructuringResult,
    Transcription,
)

OLD_MEETINGS_DIR = "reuniones"
NEW_MEETINGS_DIR = "meetings"
WEB_VIDEOS_DIR = "web-videos"

# Old file name -> new file name, for the files this script rewrites.
OLD_STATE_FILE = "estado.json"
OLD_TIMELINE_FILE = "linea_tiempo.json"
OLD_STRUCTURE_FILE = "estructura.json"
OLD_TRANSCRIPTION_FILE = "transcripcion.json"
FRAMES_FILE = "frames.json"
RENAMED_FILES = {
    OLD_STATE_FILE: STATE_FILE,
    OLD_TIMELINE_FILE: TIMELINE_FILE,
    OLD_STRUCTURE_FILE: STRUCTURE_FILE,
    OLD_TRANSCRIPTION_FILE: TRANSCRIPTION_FILE,
}

EVENT_KEYS = {
    "tipo": "type",
    "hablante": "speaker",
    "texto": "text",
    "descripcion": "description",
    "ids_visibles": "visible_ids",
}
TYPE_VALUES = {"voz": "voice", "pantalla": "screen", "registro": "record"}
RECORD_KEYS = {
    "historia_id": "story_id",
    "titulo": "title",
    "segmentos": "segments",
    "resumen": "summary",
    "comportamiento_esperado": "expected_behavior",
    "casos_de_prueba": "test_cases",
    "casos_borde": "edge_cases",
    "preguntas_abiertas": "open_questions",
    "capturas_clave": "key_screenshots",
    "confianza_id": "id_confidence",
    "motivo_confianza": "confidence_reason",
}
SEGMENT_KEYS = {"inicio": "start", "fin": "end"}
TEST_CASE_KEYS = {"descripcion": "description", "minuto": "minute"}
UNASSIGNED_KEYS = {"inicio": "start", "fin": "end", "motivo": "reason"}
REJECTION_KEYS = {
    "seccion": "section",
    "indice": "index",
    "historia_id": "story_id",
    "motivos": "reasons",
}
SECTION_VALUES = {"historias": "stories", "sin_asignar": "unassigned"}
USAGE_KEYS = {
    "agente": "agent",
    "modelo": "model",
    "tokens_entrada": "input_tokens",
    "tokens_salida": "output_tokens",
    "costo_usd": "cost_usd",
}
AGENT_VALUES = {"estructurador": "structurer"}

_frames_json = TypeAdapter(list[ScreenEvent])


class ConversionError(ValueError):
    """An old file could not be converted into a valid new one."""


# --- Pure conversion (no disk access) ---------------------------------------------


def rename_keys(obj: dict[str, Any], mapping: dict[str, str]) -> dict[str, Any]:
    """Renames the keys of ``obj``; keys missing from ``mapping`` stay as they are.

    Already-English input passes through unchanged, so converting twice is safe.
    """
    return {mapping.get(key, key): value for key, value in obj.items()}


def convert_event(event: dict[str, Any]) -> dict[str, Any]:
    new = rename_keys(event, EVENT_KEYS)
    if "type" in new:
        new["type"] = TYPE_VALUES.get(new["type"], new["type"])
    return new


def convert_record(record: dict[str, Any]) -> dict[str, Any]:
    new = rename_keys(record, RECORD_KEYS)
    new["segments"] = [rename_keys(s, SEGMENT_KEYS) for s in new.get("segments", [])]
    new["test_cases"] = [rename_keys(c, TEST_CASE_KEYS) for c in new.get("test_cases", [])]
    return new


def convert_timeline(old: dict[str, Any]) -> Timeline:
    new = rename_keys(
        old, {"reunion_id": "meeting_id", "fecha": "meeting_date", "eventos": "events"}
    )
    new["events"] = [convert_event(e) for e in new.get("events", [])]
    return Timeline.model_validate(new)


def convert_frames(old: list[dict[str, Any]]) -> list[ScreenEvent]:
    return _frames_json.validate_python([convert_event(e) for e in old])


def convert_structure(old: dict[str, Any]) -> StructuringResult:
    new = rename_keys(
        old,
        {"reunion_id": "meeting_id", "validacion": "validation", "intentos": "attempts",
         "consumo": "usage"},
    )  # fmt: skip
    validation = rename_keys(
        new.get("validation", {}),
        {"validos": "valid", "sin_asignar": "unassigned", "rechazados": "rejected"},
    )
    validation["valid"] = [
        {"record": convert_record(v.get("registro", v.get("record", {}))),
         "needs_review": v.get("revision", v.get("needs_review"))}
        for v in validation.get("valid", [])
    ]  # fmt: skip
    validation["unassigned"] = [
        rename_keys(u, UNASSIGNED_KEYS) for u in validation.get("unassigned", [])
    ]
    rejected = []
    for r in validation.get("rejected", []):
        item = rename_keys(r, REJECTION_KEYS)
        item["section"] = SECTION_VALUES.get(item.get("section", ""), item.get("section"))
        rejected.append(item)
    validation["rejected"] = rejected
    new["validation"] = validation
    usage = []
    for u in new.get("usage", []):
        item = rename_keys(u, USAGE_KEYS)
        item["agent"] = AGENT_VALUES.get(item.get("agent", ""), item.get("agent"))
        usage.append(item)
    new["usage"] = usage
    return StructuringResult.model_validate(new)


def convert_transcription(old: dict[str, Any]) -> Transcription:
    new = rename_keys(
        old, {"huella_video": "video_fingerprint", "modelo": "model", "eventos": "events"}
    )
    new["events"] = [convert_event(e) for e in new.get("events", [])]
    return Transcription.model_validate(new)


def convert_state(old: dict[str, Any], new_fingerprints: dict[str, str]) -> MeetingState:
    """Renames the state and its file names; converted files get their new fingerprint."""
    new = rename_keys(old, {"reunion_id": "meeting_id", "archivos": "files", "pasos": "steps"})
    files = {RENAMED_FILES.get(name, name): fp for name, fp in new.get("files", {}).items()}
    files.update(new_fingerprints)
    new["files"] = files
    return MeetingState.model_validate(new)


def to_bytes(model: BaseModel) -> bytes:
    """Serialized exactly like the pipeline does, so fingerprints match."""
    return model.model_dump_json(indent=2).encode()


# --- Disk ----------------------------------------------------------------------------


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _link_or_copy(source: Path, destination: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, destination, copy_function=_link_or_copy_file)
    else:
        _link_or_copy_file(source, destination)


def _link_or_copy_file(source: str | Path, destination: str | Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ConversionError(f"{path.name} no es JSON válido: {error}") from error


def migrate_meeting(source: Path, destination: Path) -> list[str]:
    """Writes ``destination`` from the old meeting folder ``source``. Returns warnings.

    Raises ``ConversionError`` if a file to convert does not validate; in that
    case nothing is left in ``destination``.
    """
    warnings: list[str] = []
    converted: dict[str, bytes] = {}
    try:
        if (source / OLD_TIMELINE_FILE).is_file():
            converted[TIMELINE_FILE] = to_bytes(
                convert_timeline(_read_json(source / OLD_TIMELINE_FILE))
            )
        if (source / OLD_STRUCTURE_FILE).is_file():
            converted[STRUCTURE_FILE] = to_bytes(
                convert_structure(_read_json(source / OLD_STRUCTURE_FILE))
            )
        if (source / OLD_TRANSCRIPTION_FILE).is_file():
            converted[TRANSCRIPTION_FILE] = to_bytes(
                convert_transcription(_read_json(source / OLD_TRANSCRIPTION_FILE))
            )
        if (source / FRAMES_FILE).is_file():
            converted[FRAMES_FILE] = _frames_json.dump_json(
                convert_frames(_read_json(source / FRAMES_FILE)), indent=2
            )
        fingerprints = {name: _sha256(content) for name, content in converted.items()}
        if (source / OLD_STATE_FILE).is_file():
            state = convert_state(_read_json(source / OLD_STATE_FILE), fingerprints)
            converted[STATE_FILE] = to_bytes(state)
        else:
            warnings.append(
                f"{source.name}: no tiene {OLD_STATE_FILE}; el próximo qa ingest lo crea"
            )
    except ValidationError as error:
        raise ConversionError(
            f"{source.name}: un archivo no tiene el formato esperado.\n{error}"
        ) from error

    destination.mkdir(parents=True)
    for name, content in converted.items():
        (destination / name).write_bytes(content)
    handled = set(RENAMED_FILES) | {FRAMES_FILE}
    for entry in sorted(source.iterdir()):
        if entry.name not in handled:
            _link_or_copy(entry, destination / entry.name)
    return warnings


def migrate(source_dir: Path, destination_dir: Path, force: bool) -> int:
    """Migrates every meeting and the web-videos cache. Returns the process exit code."""
    old_meetings = source_dir / OLD_MEETINGS_DIR
    if not old_meetings.is_dir():
        print(f"No hay reuniones que convertir en {old_meetings}.")
        return 1
    new_meetings = destination_dir / NEW_MEETINGS_DIR
    errors = 0
    migrated = skipped = 0
    for folder in sorted(p for p in old_meetings.iterdir() if p.is_dir()):
        target = new_meetings / folder.name
        if target.exists():
            if not force:
                print(
                    f"- {folder.name}: ya existe en {target}; se omite "
                    "(usa --forzar para reemplazarla)."
                )
                skipped += 1
                continue
            shutil.rmtree(target)
        try:
            warnings = migrate_meeting(folder, target)
        except ConversionError as error:
            print(f"✗ {error}", file=sys.stderr)
            errors += 1
            continue
        migrated += 1
        print(f"✓ {folder.name} → {target}")
        for warning in warnings:
            print(f"  aviso: {warning}")

    cache = source_dir / WEB_VIDEOS_DIR
    if cache.is_dir():
        for entry in sorted(cache.iterdir()):
            target = destination_dir / WEB_VIDEOS_DIR / entry.name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                _link_or_copy(entry, target)
        print(f"✓ caché de web-videos → {destination_dir / WEB_VIDEOS_DIR}")

    print(
        f"\nListo: {migrated} convertida(s), {skipped} omitida(s), {errors} con error. "
        f"{source_dir} no se tocó; bórrala a mano cuando hayas revisado {destination_dir}."
    )
    return 1 if errors else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convierte la carpeta de datos del formato en español (datos/reuniones) "
        "al formato en inglés (data/meetings), sin volver a llamar al modelo."
    )
    parser.add_argument(
        "--origen", type=Path, default=Path("datos"), help="Carpeta vieja (por defecto: datos)"
    )
    parser.add_argument(
        "--destino", type=Path, default=Path("data"), help="Carpeta nueva (por defecto: data)"
    )
    parser.add_argument(
        "--forzar", action="store_true", help="Reemplaza reuniones que ya existan en el destino"
    )
    args = parser.parse_args()
    return migrate(args.origen, args.destino, args.forzar)


if __name__ == "__main__":
    sys.exit(main())
