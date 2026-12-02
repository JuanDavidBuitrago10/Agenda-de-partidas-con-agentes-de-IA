"""RF-06 y RF-09 contra Postgres real (base de pruebas aparte), sin modelos reales."""

import json
import shutil
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import psycopg
import pytest
from tests.unit.fake_clients import ModeloGuionado
from tests.unit.fake_embeddings import EmbeddingsFalsos
from tests.unit.reference_output import reference_output

from qa_stories import pipeline
from qa_stories.ingestion.simulated import SimulatedSource
from qa_stories.persistence import repositories
from qa_stories.persistence.db import apply_migrations

pytestmark = pytest.mark.db

DbConnection = psycopg.Connection[tuple[Any, ...]]
UTC = ZoneInfo("UTC")


def preparar(fixtures: Path, dir_datos: Path, salida: dict[str, Any] | None = None) -> list[str]:
    """Ingiere, preprocesa y estructura (con cliente falso) cada grabación."""
    llamada = pipeline.ingerir(SimulatedSource(fixtures), "sim-2611", dir_datos)
    ids = []
    for parte in llamada.meetings:
        pipeline.preprocesar(parte.meeting_id, dir_datos, UTC)
        respuesta = json.dumps(salida or reference_output(), ensure_ascii=False)
        pipeline.estructurar(parte.meeting_id, dir_datos, ModeloGuionado(respuesta), 2)
        ids.append(parte.meeting_id)
    return ids


@pytest.fixture
def dir_datos(tmp_path: Path, dir_sim_2611: Path) -> Path:
    datos = tmp_path / "datos"
    preparar(dir_sim_2611.parent, datos)
    return datos


def contar(connection: DbConnection, tabla: str, meeting_id: str | None = None) -> int:
    consulta = f"SELECT count(*) FROM {tabla}"  # tabla viene de la prueba, no del usuario
    if meeting_id is None:
        fila = connection.execute(consulta).fetchone()  # type: ignore[call-overload]
    else:
        fila = connection.execute(  # type: ignore[call-overload]
            consulta + " WHERE meeting_id = %s", (meeting_id,)
        ).fetchone()
    assert fila is not None
    return int(fila[0])


# --- Migraciones -------------------------------------------------------------------------


def test_migraciones_son_idempotentes(connection: DbConnection) -> None:
    assert apply_migrations(connection) == []
    tablas = {
        fila[0]
        for fila in connection.execute(
            # The test connection works in the "pruebas" schema, not in public.
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        )
    }
    assert {
        "meetings",
        "stories",
        "story_records",
        "events",
        "chunks",
        "qa_conversations",
        "applied_migrations",
    } <= tablas


# --- RF-06: eventos antes del agente ---------------------------------------------------------


def test_registrar_eventos(connection: DbConnection, dir_datos: Path) -> None:
    assert pipeline.registrar_eventos("sim-2611", dir_datos, connection) == 40
    assert contar(connection, "events", "sim-2611") == 40
    fila = connection.execute(
        "SELECT t, type, data FROM events WHERE meeting_id = %s ORDER BY t LIMIT 1",
        ("sim-2611",),
    ).fetchone()
    assert fila is not None
    assert fila[1] == "voice"
    assert fila[2]["speaker"] == "Laura"
    # Repetir no duplica.
    pipeline.registrar_eventos("sim-2611", dir_datos, connection)
    assert contar(connection, "events", "sim-2611") == 40


# --- RF-09 ------------------------------------------------------------------------------------


def test_guardar_reunion(connection: DbConnection, dir_datos: Path) -> None:
    summary = pipeline.guardar("sim-2611", dir_datos, connection, EmbeddingsFalsos())
    assert (summary.records, summary.events) == (3, 40)
    assert contar(connection, "story_records", "sim-2611") == 3
    assert contar(connection, "chunks", "sim-2611") == summary.chunks

    reunion = connection.execute(
        "SELECT meeting_date, participants, transcript_path, processed_at"
        " FROM meetings WHERE id = %s",
        ("sim-2611",),
    ).fetchone()
    assert reunion is not None
    assert str(reunion[0]) == "2026-11-26"
    assert reunion[1] == ["Andrés", "Camila", "Laura"]
    assert reunion[2] == "meetings/sim-2611/transcript_entries.json"
    assert reunion[3] is not None

    datos = connection.execute("SELECT data FROM story_records WHERE story_id = 'HU-18'").fetchone()
    assert datos is not None
    assert len(datos[0]["segments"]) == 2


def test_reprocesar_no_duplica(connection: DbConnection, dir_datos: Path) -> None:
    primero = pipeline.guardar("sim-2611", dir_datos, connection, EmbeddingsFalsos())
    segundo = pipeline.guardar("sim-2611", dir_datos, connection, EmbeddingsFalsos())
    assert primero == segundo
    assert contar(connection, "story_records") == 3
    assert contar(connection, "events") == 40
    assert contar(connection, "chunks") == primero.chunks
    assert contar(connection, "stories") == 3


def test_reprocesar_reemplaza_lo_anterior(
    connection: DbConnection, tmp_path: Path, dir_sim_2611: Path
) -> None:
    datos = tmp_path / "datos"
    preparar(dir_sim_2611.parent, datos)
    pipeline.guardar("sim-2611", datos, connection, EmbeddingsFalsos())

    # El estructurador cambia de opinión: ahora solo encuentra HU-18.
    salida = reference_output()
    salida["stories"] = salida["stories"][:1]
    preparar(dir_sim_2611.parent, datos, salida)
    pipeline.guardar("sim-2611", datos, connection, EmbeddingsFalsos())

    ids = [f[0] for f in connection.execute("SELECT story_id FROM story_records")]
    assert ids == ["HU-18"]


def test_reemplazo_es_atomico(connection: DbConnection, dir_datos: Path) -> None:
    pipeline.guardar("sim-2611", dir_datos, connection, EmbeddingsFalsos())
    antes = contar(connection, "chunks")

    # Un fragmento que apunta a una historia inexistente viola la FK a mitad del guardado.
    linea = pipeline.leer_linea_de_tiempo(dir_datos, "sim-2611")
    estructura = pipeline.leer_estructura(dir_datos, "sim-2611")
    chunks = repositories.build_chunks(
        linea, estructura.validacion.valid, estructura.validacion.unassigned
    )
    chunks[-1] = chunks[-1].model_copy(update={"story_id": "HU-404"})
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        repositories.save_meeting(
            connection,
            pipeline.datos_reunion(dir_datos, "sim-2611", linea),
            linea,
            estructura.validacion.valid,
            chunks,
            EmbeddingsFalsos().generate([f.text for f in chunks]),
            "falso-v1",
        )
    # Nada quedó a medias: siguen los datos del guardado anterior.
    assert contar(connection, "chunks") == antes
    assert contar(connection, "story_records") == 3


def test_historia_en_dos_reuniones_tiene_dos_registros(
    connection: DbConnection, tmp_path: Path, dir_sim_2611: Path
) -> None:
    # Una segunda llamada (sim-2612) donde se vuelve a hablar de las mismas historias.
    fixtures = tmp_path / "fixtures"
    shutil.copytree(dir_sim_2611, fixtures / "sim-2611")
    shutil.copytree(dir_sim_2611, fixtures / "sim-2612")
    datos = tmp_path / "datos"
    for llamada in ("sim-2611", "sim-2612"):
        pipeline.ingerir(SimulatedSource(fixtures), llamada, datos)
        pipeline.preprocesar(llamada, datos, UTC)
        respuesta = json.dumps(reference_output(), ensure_ascii=False)
        pipeline.estructurar(llamada, datos, ModeloGuionado(respuesta), 2)
        pipeline.guardar(llamada, datos, connection, EmbeddingsFalsos())

    filas = connection.execute(
        "SELECT meeting_id FROM story_records WHERE story_id = 'HU-18' ORDER BY meeting_id"
    ).fetchall()
    assert [f[0] for f in filas] == ["sim-2611", "sim-2612"]
    assert contar(connection, "stories") == 3  # la historia es una sola


def test_fragmentos_guardan_el_modelo_de_embeddings(
    connection: DbConnection, dir_datos: Path
) -> None:
    pipeline.guardar("sim-2611", dir_datos, connection, EmbeddingsFalsos("modelo-x"))
    modelos = {f[0] for f in connection.execute("SELECT DISTINCT embedding_model FROM chunks")}
    assert modelos == {"modelo-x"}


def test_revision_se_guarda(connection: DbConnection, tmp_path: Path, dir_sim_2611: Path) -> None:
    salida = reference_output()
    salida["stories"][1]["id_confidence"] = 0.5
    datos = tmp_path / "datos"
    preparar(dir_sim_2611.parent, datos, salida)
    summary = pipeline.guardar("sim-2611", datos, connection, EmbeddingsFalsos())
    assert summary.in_review == 1
    fila = connection.execute(
        "SELECT needs_review FROM story_records WHERE story_id = 'HU-20'"
    ).fetchone()
    assert fila is not None and fila[0] is True


# --- Búsqueda -----------------------------------------------------------------------------


def test_buscar_con_filtros(connection: DbConnection, dir_datos: Path) -> None:
    embeddings = EmbeddingsFalsos()
    pipeline.guardar("sim-2611", dir_datos, connection, embeddings)
    [vector] = embeddings.generate(["límite de filas del CSV"])

    results = repositories.search(connection, vector, embeddings.model, limite=5)
    assert len(results) == 5
    distancias = [r.distance for r in results]
    assert distancias == sorted(distancias)
    assert results[0].story_id == "HU-21"

    solo_hu18 = repositories.search(connection, vector, embeddings.model, story_id="HU-18")
    assert {r.story_id for r in solo_hu18} == {"HU-18"}

    solo_voz = repositories.search(connection, vector, embeddings.model, fragment_type="voice")
    assert {r.type for r in solo_voz} == {"voice"}
    assert all(r.meeting_id == "sim-2611" and str(r.meeting_date) == "2026-11-26" for r in solo_voz)


def test_buscar_no_mezcla_modelos(connection: DbConnection, dir_datos: Path) -> None:
    pipeline.guardar("sim-2611", dir_datos, connection, EmbeddingsFalsos("modelo-a"))
    [vector] = EmbeddingsFalsos().generate(["contraseña"])
    assert repositories.search(connection, vector, "modelo-b") == []


def test_buscar_devuelve_tiempos(connection: DbConnection, dir_datos: Path) -> None:
    embeddings = EmbeddingsFalsos()
    pipeline.guardar("sim-2611", dir_datos, connection, embeddings)
    [vector] = embeddings.generate(["cancela en la ventana de Google"])
    voz = repositories.search(
        connection, vector, embeddings.model, fragment_type="voice", limite=1
    )[0]
    assert voz.start_minute == "00:06:45"
    assert voz.end_minute == "00:07:10"


# --- Durabilidad: lo guardado se ve desde otra conexión ----------------------------------------


def test_lo_guardado_sobrevive_al_cerrar_la_conexion(url_pruebas: str, dir_datos: Path) -> None:
    # Regresión: sin autocommit, todo quedaba en una transacción implícita que se
    # deshacía al cerrar. Las otras pruebas no lo veían porque leían por la misma
    # conexión que escribió.
    from tests.integration.conftest import reiniciar_esquema_de_pruebas

    from qa_stories.persistence.db import connect

    reiniciar_esquema_de_pruebas(url_pruebas)

    escritura = connect(url_pruebas)
    apply_migrations(escritura)
    pipeline.registrar_eventos("sim-2611", dir_datos, escritura)
    summary = pipeline.guardar("sim-2611", dir_datos, escritura, EmbeddingsFalsos())
    escritura.close()

    with psycopg.connect(url_pruebas) as lectura:
        assert contar(lectura, "story_records") == 3
        assert contar(lectura, "events") == 40
        assert contar(lectura, "chunks") == summary.chunks
        aplicadas = lectura.execute("SELECT name FROM applied_migrations").fetchall()
        assert [f[0] for f in aplicadas] == [
            "001_esquema_inicial.sql",
            "002_embeddings_1024.sql",
            "003_english_names.sql",
        ]
