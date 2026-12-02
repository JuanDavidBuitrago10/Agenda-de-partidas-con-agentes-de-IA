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
from qa_stories.persistence.db import aplicar_migraciones

pytestmark = pytest.mark.db

Conexion = psycopg.Connection[tuple[Any, ...]]
UTC = ZoneInfo("UTC")


def preparar(fixtures: Path, dir_datos: Path, salida: dict[str, Any] | None = None) -> list[str]:
    """Ingiere, preprocesa y estructura (con cliente falso) cada grabación."""
    llamada = pipeline.ingerir(SimulatedSource(fixtures), "sim-2611", dir_datos)
    ids = []
    for parte in llamada.reuniones:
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


def contar(conexion: Conexion, tabla: str, meeting_id: str | None = None) -> int:
    consulta = f"SELECT count(*) FROM {tabla}"  # tabla viene de la prueba, no del usuario
    if meeting_id is None:
        fila = conexion.execute(consulta).fetchone()  # type: ignore[call-overload]
    else:
        fila = conexion.execute(  # type: ignore[call-overload]
            consulta + " WHERE reunion_id = %s", (meeting_id,)
        ).fetchone()
    assert fila is not None
    return int(fila[0])


# --- Migraciones -------------------------------------------------------------------------


def test_migraciones_son_idempotentes(conexion: Conexion) -> None:
    assert aplicar_migraciones(conexion) == []
    tablas = {
        fila[0]
        for fila in conexion.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
    }
    assert {
        "reuniones",
        "historias",
        "registros_historia",
        "eventos",
        "fragmentos",
        "conversaciones_qa",
    } <= tablas


# --- RF-06: eventos antes del agente ---------------------------------------------------------


def test_registrar_eventos(conexion: Conexion, dir_datos: Path) -> None:
    assert pipeline.registrar_eventos("sim-2611", dir_datos, conexion) == 40
    assert contar(conexion, "eventos", "sim-2611") == 40
    fila = conexion.execute(
        "SELECT t, tipo, datos FROM eventos WHERE reunion_id = %s ORDER BY t LIMIT 1",
        ("sim-2611",),
    ).fetchone()
    assert fila is not None
    assert fila[1] == "voice"
    assert fila[2]["speaker"] == "Laura"
    # Repetir no duplica.
    pipeline.registrar_eventos("sim-2611", dir_datos, conexion)
    assert contar(conexion, "eventos", "sim-2611") == 40


# --- RF-09 ------------------------------------------------------------------------------------


def test_guardar_reunion(conexion: Conexion, dir_datos: Path) -> None:
    summary = pipeline.guardar("sim-2611", dir_datos, conexion, EmbeddingsFalsos())
    assert (summary.registros, summary.events) == (3, 40)
    assert contar(conexion, "registros_historia", "sim-2611") == 3
    assert contar(conexion, "fragmentos", "sim-2611") == summary.fragmentos

    reunion = conexion.execute(
        "SELECT fecha, participantes, ruta_transcript, procesada_en FROM reuniones WHERE id = %s",
        ("sim-2611",),
    ).fetchone()
    assert reunion is not None
    assert str(reunion[0]) == "2026-11-26"
    assert reunion[1] == ["Andrés", "Camila", "Laura"]
    assert reunion[2] == "meetings/sim-2611/transcript_entries.json"
    assert reunion[3] is not None

    datos = conexion.execute(
        "SELECT datos FROM registros_historia WHERE historia_id = 'HU-18'"
    ).fetchone()
    assert datos is not None
    assert len(datos[0]["segments"]) == 2


def test_reprocesar_no_duplica(conexion: Conexion, dir_datos: Path) -> None:
    primero = pipeline.guardar("sim-2611", dir_datos, conexion, EmbeddingsFalsos())
    segundo = pipeline.guardar("sim-2611", dir_datos, conexion, EmbeddingsFalsos())
    assert primero == segundo
    assert contar(conexion, "registros_historia") == 3
    assert contar(conexion, "eventos") == 40
    assert contar(conexion, "fragmentos") == primero.fragmentos
    assert contar(conexion, "historias") == 3


def test_reprocesar_reemplaza_lo_anterior(
    conexion: Conexion, tmp_path: Path, dir_sim_2611: Path
) -> None:
    datos = tmp_path / "datos"
    preparar(dir_sim_2611.parent, datos)
    pipeline.guardar("sim-2611", datos, conexion, EmbeddingsFalsos())

    # El estructurador cambia de opinión: ahora solo encuentra HU-18.
    salida = reference_output()
    salida["stories"] = salida["stories"][:1]
    preparar(dir_sim_2611.parent, datos, salida)
    pipeline.guardar("sim-2611", datos, conexion, EmbeddingsFalsos())

    ids = [f[0] for f in conexion.execute("SELECT historia_id FROM registros_historia")]
    assert ids == ["HU-18"]


def test_reemplazo_es_atomico(conexion: Conexion, dir_datos: Path) -> None:
    pipeline.guardar("sim-2611", dir_datos, conexion, EmbeddingsFalsos())
    antes = contar(conexion, "fragmentos")

    # Un fragmento que apunta a una historia inexistente viola la FK a mitad del guardado.
    linea = pipeline.leer_linea_de_tiempo(dir_datos, "sim-2611")
    estructura = pipeline.leer_estructura(dir_datos, "sim-2611")
    fragmentos = repositories.armar_fragmentos(
        linea, estructura.validacion.valid, estructura.validacion.unassigned
    )
    fragmentos[-1] = fragmentos[-1].model_copy(update={"story_id": "HU-404"})
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        repositories.guardar_reunion(
            conexion,
            pipeline.datos_reunion(dir_datos, "sim-2611", linea),
            linea,
            estructura.validacion.valid,
            fragmentos,
            EmbeddingsFalsos().generar([f.text for f in fragmentos]),
            "falso-v1",
        )
    # Nada quedó a medias: siguen los datos del guardado anterior.
    assert contar(conexion, "fragmentos") == antes
    assert contar(conexion, "registros_historia") == 3


def test_historia_en_dos_reuniones_tiene_dos_registros(
    conexion: Conexion, tmp_path: Path, dir_sim_2611: Path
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
        pipeline.guardar(llamada, datos, conexion, EmbeddingsFalsos())

    filas = conexion.execute(
        "SELECT reunion_id FROM registros_historia WHERE historia_id = 'HU-18' ORDER BY reunion_id"
    ).fetchall()
    assert [f[0] for f in filas] == ["sim-2611", "sim-2612"]
    assert contar(conexion, "historias") == 3  # la historia es una sola


def test_fragmentos_guardan_el_modelo_de_embeddings(conexion: Conexion, dir_datos: Path) -> None:
    pipeline.guardar("sim-2611", dir_datos, conexion, EmbeddingsFalsos("modelo-x"))
    modelos = {f[0] for f in conexion.execute("SELECT DISTINCT modelo_embedding FROM fragmentos")}
    assert modelos == {"modelo-x"}


def test_revision_se_guarda(conexion: Conexion, tmp_path: Path, dir_sim_2611: Path) -> None:
    salida = reference_output()
    salida["stories"][1]["id_confidence"] = 0.5
    datos = tmp_path / "datos"
    preparar(dir_sim_2611.parent, datos, salida)
    summary = pipeline.guardar("sim-2611", datos, conexion, EmbeddingsFalsos())
    assert summary.in_review == 1
    fila = conexion.execute(
        "SELECT revision FROM registros_historia WHERE historia_id = 'HU-20'"
    ).fetchone()
    assert fila is not None and fila[0] is True


# --- Búsqueda -----------------------------------------------------------------------------


def test_buscar_con_filtros(conexion: Conexion, dir_datos: Path) -> None:
    embeddings = EmbeddingsFalsos()
    pipeline.guardar("sim-2611", dir_datos, conexion, embeddings)
    [vector] = embeddings.generar(["límite de filas del CSV"])

    resultados = repositories.buscar(conexion, vector, embeddings.modelo, limite=5)
    assert len(resultados) == 5
    distancias = [r.distancia for r in resultados]
    assert distancias == sorted(distancias)
    assert resultados[0].story_id == "HU-21"

    solo_hu18 = repositories.buscar(conexion, vector, embeddings.modelo, story_id="HU-18")
    assert {r.story_id for r in solo_hu18} == {"HU-18"}

    solo_voz = repositories.buscar(conexion, vector, embeddings.modelo, fragment_type="voice")
    assert {r.type for r in solo_voz} == {"voice"}
    assert all(r.meeting_id == "sim-2611" and str(r.meeting_date) == "2026-11-26" for r in solo_voz)


def test_buscar_no_mezcla_modelos(conexion: Conexion, dir_datos: Path) -> None:
    pipeline.guardar("sim-2611", dir_datos, conexion, EmbeddingsFalsos("modelo-a"))
    [vector] = EmbeddingsFalsos().generar(["contraseña"])
    assert repositories.buscar(conexion, vector, "modelo-b") == []


def test_buscar_devuelve_tiempos(conexion: Conexion, dir_datos: Path) -> None:
    embeddings = EmbeddingsFalsos()
    pipeline.guardar("sim-2611", dir_datos, conexion, embeddings)
    [vector] = embeddings.generar(["cancela en la ventana de Google"])
    voz = repositories.buscar(conexion, vector, embeddings.modelo, fragment_type="voice", limite=1)[
        0
    ]
    assert voz.minuto_inicio == "00:06:45"
    assert voz.minuto_fin == "00:07:10"


# --- Durabilidad: lo guardado se ve desde otra conexión ----------------------------------------


def test_lo_guardado_sobrevive_al_cerrar_la_conexion(url_pruebas: str, dir_datos: Path) -> None:
    # Regresión: sin autocommit, todo quedaba en una transacción implícita que se
    # deshacía al cerrar. Las otras pruebas no lo veían porque leían por la misma
    # conexión que escribió.
    from tests.integration.conftest import reiniciar_esquema_de_pruebas

    from qa_stories.persistence.db import conectar

    reiniciar_esquema_de_pruebas(url_pruebas)

    escritura = conectar(url_pruebas)
    aplicar_migraciones(escritura)
    pipeline.registrar_eventos("sim-2611", dir_datos, escritura)
    summary = pipeline.guardar("sim-2611", dir_datos, escritura, EmbeddingsFalsos())
    escritura.close()

    with psycopg.connect(url_pruebas) as lectura:
        assert contar(lectura, "registros_historia") == 3
        assert contar(lectura, "eventos") == 40
        assert contar(lectura, "fragmentos") == summary.fragmentos
        aplicadas = lectura.execute("SELECT nombre FROM migraciones_aplicadas").fetchall()
        assert [f[0] for f in aplicadas] == [
            "001_esquema_inicial.sql",
            "002_embeddings_1024.sql",
        ]
