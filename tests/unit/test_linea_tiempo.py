"""RF-06: línea de tiempo. Función pura, sin disco."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from qa_historias.dominio.modelos import (
    PATRON_TIEMPO,
    EventoPantalla,
    EventoVoz,
    segundos_a_tiempo,
    tiempo_a_segundos,
)
from qa_historias.ingesta.base import ReunionCruda, leer_carpeta_reunion
from qa_historias.ingesta.modelos_meet import ListRecordingsResponse, Recording
from qa_historias.preprocesamiento.linea_tiempo import (
    HABLANTE_DESCONOCIDO,
    LineaDeTiempoInvalida,
    construir_linea_de_tiempo,
    desplazamiento,
)

UTC_ZONA = ZoneInfo("UTC")
INICIO = datetime(2026, 11, 26, 15, 0, 0, tzinfo=UTC)


@pytest.fixture
def reunion(dir_sim_2611: Path) -> ReunionCruda:
    return leer_carpeta_reunion(dir_sim_2611)


def linea_sim(reunion: ReunionCruda, zona: ZoneInfo = UTC_ZONA) -> Any:
    assert reunion.frames is not None
    return construir_linea_de_tiempo("sim-2611", reunion, reunion.frames, zona)


def con_grabacion(reunion: ReunionCruda, **cambios: Any) -> ReunionCruda:
    grabacion = reunion.grabaciones.recordings[0].model_copy(update=cambios)
    return reunion.model_copy(
        update={"grabaciones": ListRecordingsResponse(recordings=[grabacion])}
    )


# --- Conversión de tiempos ---------------------------------------------------------


@pytest.mark.parametrize(
    ("segundos", "texto"),
    [
        (0, "00:00:00"),
        (59, "00:00:59"),
        (545, "00:09:05"),
        (3600, "01:00:00"),
        (359999, "99:59:59"),
    ],
)
def test_ida_y_vuelta_de_tiempos(segundos: int, texto: str) -> None:
    assert segundos_a_tiempo(segundos) == texto
    assert tiempo_a_segundos(texto) == segundos


@pytest.mark.parametrize("segundos", [-1, 360000])
def test_tiempos_fuera_de_rango(segundos: int) -> None:
    with pytest.raises(ValueError):
        segundos_a_tiempo(segundos)


def test_desplazamiento_trunca_los_segundos() -> None:
    instante = INICIO + timedelta(minutes=9, seconds=5, milliseconds=900)
    assert desplazamiento(instante, INICIO) == "00:09:05"


def test_desplazamiento_anterior_al_inicio_falla() -> None:
    with pytest.raises(LineaDeTiempoInvalida):
        desplazamiento(INICIO - timedelta(seconds=1), INICIO)


# --- Criterio de la fase 2 y de RF-06 ------------------------------------------------


def test_sim_2611_tiene_40_eventos_ordenados(reunion: ReunionCruda) -> None:
    linea = linea_sim(reunion)
    assert len(linea.eventos) == 40
    segundos = [tiempo_a_segundos(e.t) for e in linea.eventos]
    assert segundos == sorted(segundos)


def test_cada_evento_tiene_t_y_tipo(reunion: ReunionCruda) -> None:
    import re

    for evento in linea_sim(reunion).eventos:
        assert re.fullmatch(PATRON_TIEMPO, evento.t)
        assert evento.tipo in {"voz", "pantalla"}


def test_voz_traducida_con_nombres_y_tiempos_relativos(reunion: ReunionCruda) -> None:
    voces = [e for e in linea_sim(reunion).eventos if isinstance(e, EventoVoz)]
    assert len(voces) == 30
    assert (voces[0].t, voces[0].hablante) == ("00:00:15", "Laura")
    vuelta = next(v for v in voces if v.t == "00:09:05")
    assert vuelta.hablante == "Laura"
    assert "recuperar contraseña" in vuelta.texto
    assert {v.hablante for v in voces} == {"Laura", "Andrés", "Camila"}


def test_pantalla_se_conserva_tal_cual(reunion: ReunionCruda) -> None:
    pantallas = [e for e in linea_sim(reunion).eventos if isinstance(e, EventoPantalla)]
    assert reunion.frames == pantallas


def test_reunion_id_y_fecha(reunion: ReunionCruda) -> None:
    linea = linea_sim(reunion)
    assert linea.reunion_id == "sim-2611"
    assert linea.fecha == date(2026, 11, 26)


# --- Reglas de tiempo -----------------------------------------------------------------


def test_entrada_anterior_a_la_grabacion_falla(reunion: ReunionCruda) -> None:
    # La grabación empezó 2 minutos después de la llamada y el transcript no se
    # filtró: la entrada de 00:00:15 quedaría con tiempo negativo.
    # dividir_por_grabacion la habría excluido; aquí se exige coherencia.
    tarde = con_grabacion(reunion, start_time=INICIO + timedelta(minutes=2))
    with pytest.raises(LineaDeTiempoInvalida, match="anterior al inicio"):
        construir_linea_de_tiempo("x", tarde, [], UTC_ZONA)


def test_tiempos_relativos_con_transcript_filtrado(reunion: ReunionCruda) -> None:
    inicio = INICIO + timedelta(minutes=10)
    entradas = [e for e in reunion.entradas_transcript.transcript_entries if e.start_time >= inicio]
    segunda = con_grabacion(reunion, start_time=inicio).model_copy(
        update={
            "entradas_transcript": reunion.entradas_transcript.model_copy(
                update={"transcript_entries": entradas}
            )
        }
    )
    linea = construir_linea_de_tiempo("x-rec-2", segunda, [], UTC_ZONA)
    # "Ahora la HU-21" es 00:10:20 de la llamada → 00:00:20 del segundo video.
    assert linea.eventos[0].t == "00:00:20"


def test_pantalla_antes_que_voz_en_el_mismo_segundo(reunion: ReunionCruda) -> None:
    pantalla = EventoPantalla(t="00:00:15", frame="f.png", descripcion="Pantalla inicial")
    linea = construir_linea_de_tiempo("x", reunion, [pantalla], UTC_ZONA)
    assert [e.tipo for e in linea.eventos[:2]] == ["pantalla", "voz"]


def test_participante_desconocido(reunion: ReunionCruda) -> None:
    sin_participantes = reunion.model_copy(
        update={"participantes": reunion.participantes.model_copy(update={"participants": []})}
    )
    linea = construir_linea_de_tiempo("x", sin_participantes, [], UTC_ZONA)
    assert all(
        isinstance(e, EventoVoz) and e.hablante == HABLANTE_DESCONOCIDO for e in linea.eventos
    )


def test_fecha_segun_zona_horaria(reunion: ReunionCruda) -> None:
    # 02:00 UTC del 27 son las 21:00 del 26 en Bogotá.
    noche = datetime(2026, 11, 27, 2, 0, 0, tzinfo=UTC)
    tarde = con_grabacion(reunion, start_time=noche).model_copy(
        update={
            "entradas_transcript": reunion.entradas_transcript.model_copy(
                update={"transcript_entries": []}
            )
        }
    )
    assert construir_linea_de_tiempo("x", tarde, [], UTC_ZONA).fecha == date(2026, 11, 27)
    bogota = ZoneInfo("America/Bogota")
    assert construir_linea_de_tiempo("x", tarde, [], bogota).fecha == date(2026, 11, 26)


def test_exige_exactamente_una_grabacion(reunion: ReunionCruda) -> None:
    grabacion: Recording = reunion.grabaciones.recordings[0]
    dos = reunion.model_copy(
        update={"grabaciones": ListRecordingsResponse(recordings=[grabacion, grabacion])}
    )
    with pytest.raises(LineaDeTiempoInvalida, match="una grabación"):
        construir_linea_de_tiempo("x", dos, [], UTC_ZONA)


def test_voz_transcrita_reemplaza_al_transcript_de_meet(reunion: ReunionCruda) -> None:
    assert reunion.frames is not None
    voz = [EventoVoz(t="00:00:07", hablante=HABLANTE_DESCONOCIDO, texto="Hola")]

    linea = construir_linea_de_tiempo("x", reunion, reunion.frames, UTC_ZONA, voz)

    voces = [e for e in linea.eventos if e.tipo == "voz"]
    assert voces == voz
    assert len(linea.eventos) == 1 + len(reunion.frames)
    assert [e.t for e in linea.eventos] == sorted(e.t for e in linea.eventos)
