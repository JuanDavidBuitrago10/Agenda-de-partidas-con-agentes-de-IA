"""Migration 003 on a database created before it (Spanish names, old data).

Builds the pre-003 state by hand: tracking table ``migraciones_aplicadas``,
migrations 001 and 002, and rows in the old format. Then ``apply_migrations``
must rename the tracking table, run only 003 and translate the stored data, so
nobody has to reprocess their meetings.
"""

import json
import uuid
from datetime import timedelta
from typing import Any

import psycopg
import pytest
from psycopg.types.json import Jsonb
from tests.integration.conftest import reiniciar_esquema_de_pruebas

from qa_stories.domain.models import StoryRecord, Timeline
from qa_stories.persistence import repositories
from qa_stories.persistence.db import MIGRATIONS_DIR, apply_migrations, connect

pytestmark = pytest.mark.db

DbConnection = psycopg.Connection[tuple[Any, ...]]

OLD_RECORD = {
    "historia_id": "HU-20",
    "titulo": "Recuperar contraseña",
    "segmentos": [{"inicio": "00:01:00", "fin": "00:02:00"}],
    "resumen": "Se envía un enlace.",
    "comportamiento_esperado": ["El enlace vence en 24 h"],
    "casos_de_prueba": [{"descripcion": "Enlace vencido", "minuto": "00:01:30"}],
    "casos_borde": [],
    "preguntas_abiertas": [],
    "capturas_clave": ["frames/x/0130.png"],
    "confianza_id": 0.9,
    "motivo_confianza": "Se dice el ID.",
}
OLD_VOICE = {"t": "00:01:30", "tipo": "voz", "hablante": "Laura", "texto": "La HU-20."}
OLD_SCREEN = {
    "t": "00:01:30",
    "tipo": "pantalla",
    "frame": "frames/x/0130.png",
    "descripcion": "Jira",
    "ids_visibles": ["HU-20"],
}
OLD_MESSAGES = [
    {"rol": "usuario", "texto": "¿Y la HU-20?", "herramientas": [], "en": "2026-12-01T10:00:00Z"},
    {
        "rol": "asistente",
        "texto": "Trata del enlace.",
        "herramientas": [
            {"nombre": "obtener_historia", "argumentos": {"historia_id": "HU-20"}, "resultados": 1}
        ],
        "en": "2026-12-01T10:00:05Z",
    },
]


def _old_database(connection: DbConnection) -> uuid.UUID:
    """The state of a database that ran 001 and 002 before this migration existed."""
    with connection.transaction():
        connection.execute(
            "CREATE TABLE migraciones_aplicadas ("
            " nombre text PRIMARY KEY, aplicada_en timestamptz NOT NULL DEFAULT now())"
        )
        for name in ("001_esquema_inicial.sql", "002_embeddings_1024.sql"):
            connection.execute((MIGRATIONS_DIR / name).read_text(encoding="utf-8"))
            connection.execute("INSERT INTO migraciones_aplicadas (nombre) VALUES (%s)", (name,))
        connection.execute(
            "INSERT INTO reuniones (id, fecha, participantes, ruta_video, ruta_transcript)"
            " VALUES ('r1', '2026-12-01', '{Laura}', 'reuniones/r1/video.mp4',"
            " 'reuniones/r1/transcript_entries.json')"
        )
        connection.execute("INSERT INTO historias (id, titulo) VALUES ('HU-20', 'Recuperar')")
        connection.execute(
            "INSERT INTO registros_historia (historia_id, reunion_id, datos, revision)"
            " VALUES ('HU-20', 'r1', %s, false)",
            (Jsonb(OLD_RECORD),),
        )
        for event in (OLD_VOICE, OLD_SCREEN):
            connection.execute(
                "INSERT INTO eventos (reunion_id, t, tipo, datos) VALUES ('r1', %s, %s, %s)",
                (timedelta(seconds=90), event["tipo"], Jsonb(event)),
            )
        connection.execute(
            "INSERT INTO fragmentos (id, reunion_id, historia_id, tipo, texto, modelo_embedding)"
            " VALUES (%s, 'r1', NULL, 'registro', 'Tramo sin asignar', 'm')",
            (uuid.uuid4(),),
        )
        conversation_id = uuid.uuid4()
        connection.execute(
            "INSERT INTO conversaciones_qa (id, mensajes) VALUES (%s, %s)",
            (conversation_id, Jsonb(OLD_MESSAGES)),
        )
    return conversation_id


@pytest.fixture
def old_database(url_pruebas: str) -> tuple[DbConnection, uuid.UUID]:
    reiniciar_esquema_de_pruebas(url_pruebas)
    connection = connect(url_pruebas)
    conversation_id = _old_database(connection)
    return connection, conversation_id


def test_only_003_runs_and_tracking_table_is_renamed(
    old_database: tuple[DbConnection, uuid.UUID],
) -> None:
    connection, _ = old_database

    # 001 and 002 are not re-applied; 003 runs, and so does any later migration.
    applied = apply_migrations(connection)
    assert applied[0] == "003_english_names.sql"
    assert all(name > "003" for name in applied)

    names = [r[0] for r in connection.execute("SELECT name FROM applied_migrations ORDER BY name")]
    assert names[:3] == [
        "001_esquema_inicial.sql",
        "002_embeddings_1024.sql",
        "003_english_names.sql",
    ]
    assert apply_migrations(connection) == []
    connection.close()


def test_stored_data_is_translated(
    old_database: tuple[DbConnection, uuid.UUID], url_pruebas: str
) -> None:
    connection, conversation_id = old_database
    apply_migrations(connection)
    connection.close()

    # Read back from another connection, through the same code the app uses.
    with connect(url_pruebas) as reader:
        [record] = repositories.get_records(reader, "HU-20")
        assert record.record == StoryRecord.model_validate(
            {
                "story_id": "HU-20",
                "title": "Recuperar contraseña",
                "segments": [{"start": "00:01:00", "end": "00:02:00"}],
                "summary": "Se envía un enlace.",
                "expected_behavior": ["El enlace vence en 24 h"],
                "test_cases": [{"description": "Enlace vencido", "minute": "00:01:30"}],
                "edge_cases": [],
                "open_questions": [],
                "key_screenshots": ["frames/x/0130.png"],
                "id_confidence": 0.9,
                "confidence_reason": "Se dice el ID.",
            }
        )

        events = [r[0] for r in reader.execute("SELECT data FROM events ORDER BY type")]
        timeline = Timeline.model_validate(
            {"meeting_id": "r1", "meeting_date": "2026-12-01", "events": events}
        )
        assert [e.type for e in timeline.events] == ["screen", "voice"]
        assert {r[0] for r in reader.execute("SELECT type FROM events")} == {"voice", "screen"}

        [screenshot] = repositories.get_screenshots(reader, "HU-20")
        assert (screenshot.t, screenshot.description) == ("00:01:30", "Jira")

        assert reader.execute("SELECT type FROM chunks").fetchall() == [("record",)]

        # The data folder is now data/meetings/, so stored relative paths follow it.
        assert reader.execute("SELECT video_path, transcript_path FROM meetings").fetchone() == (
            "meetings/r1/video.mp4",
            "meetings/r1/transcript_entries.json",
        )

        conversation = repositories.get_conversation(reader, conversation_id)
        assert conversation is not None
        assert [m.role for m in conversation.messages] == ["user", "assistant"]
        tool = conversation.messages[1].tools[0]
        assert (tool.name, tool.arguments, tool.results) == (
            "obtener_historia",
            {"story_id": "HU-20"},
            1,
        )
        [summary] = repositories.list_conversations(reader)
        assert summary.title == "¿Y la HU-20?"
        assert json.loads(json.dumps(summary.updated_at.isoformat()))
