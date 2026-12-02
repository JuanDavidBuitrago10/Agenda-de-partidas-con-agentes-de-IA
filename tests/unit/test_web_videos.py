"""Fuente web-videos: listar y descargar del servicio de videos (RF-01 a RF-03).

Sin red: el servicio se simula con ``httpx.MockTransport`` y los MP4 son
bytes armados a mano con solo las cajas que importan (``ftyp`` y
``moov/mvhd``). Una prueba con ffmpeg confirma que la cabecera se lee igual en
un MP4 de verdad.
"""

import shutil
import struct
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from qa_historias import cli, pipeline
from qa_historias.cli import app
from qa_historias.ingesta.base import ARCHIVO_TRANSCRIPT, ARCHIVO_VIDEO, ReunionNoEncontrada
from qa_historias.ingesta.web_videos import (
    ErrorWebVideos,
    FuenteWebVideos,
    id_desde_nombre,
    leer_cabecera_mp4,
)

LLAVE = "llave-de-prueba"
URL = "https://videos.ejemplo"
GRABADO = datetime(2026, 11, 26, 15, 0, 0, tzinfo=UTC)
SUBIDO = datetime(2026, 11, 28, 9, 30, 0, tzinfo=UTC)
_EPOCA = datetime(1904, 1, 1, tzinfo=UTC)


def _caja(tipo: bytes, contenido: bytes) -> bytes:
    return struct.pack(">I", 8 + len(contenido)) + tipo + contenido


def mp4(creado: datetime | None, segundos: int, version: int = 0) -> bytes:
    """Un MP4 mínimo: ``ftyp`` + ``moov/mvhd`` + ``mdat`` de relleno."""
    creado_s = int((creado - _EPOCA).total_seconds()) if creado else 0
    escala = 1000
    if version == 1:
        tiempos = struct.pack(">QQIQ", creado_s, creado_s, escala, segundos * escala)
    else:
        tiempos = struct.pack(">IIII", creado_s, creado_s, escala, segundos * escala)
    mvhd = _caja(b"mvhd", bytes([version, 0, 0, 0]) + tiempos + bytes(80))
    return (
        _caja(b"ftyp", b"isom\x00\x00\x02\x00isom")
        + _caja(b"mdat", b"\x00" * 64)
        + _caja(b"moov", mvhd)  # al final, como lo deja Meet sin "faststart"
    )


# --- id_desde_nombre -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("nombre", "esperado"),
    [
        ("Reunión QA (PO) 1.mp4", "reunion-qa-po-1"),
        ("sprint_12 - refinamiento.mp4", "sprint-12-refinamiento"),
        ("  Año   Nuevo [final].MP4", "ano-nuevo-final"),
        ("clase.mp4", "clase"),
    ],
)
def test_id_desde_nombre(nombre: str, esperado: str) -> None:
    assert id_desde_nombre(nombre) == esperado


# --- Cabecera mvhd ----------------------------------------------------------------------


@pytest.mark.parametrize("version", [0, 1])
def test_lee_fecha_y_duracion_de_mvhd(tmp_path: Path, version: int) -> None:
    ruta = tmp_path / "v.mp4"
    ruta.write_bytes(mp4(GRABADO, 3725, version))

    cabecera = leer_cabecera_mp4(ruta)

    assert cabecera.creado == GRABADO
    assert cabecera.duracion_s == 3725


def test_fecha_cero_es_sin_fecha(tmp_path: Path) -> None:
    ruta = tmp_path / "v.mp4"
    ruta.write_bytes(mp4(None, 10))
    assert leer_cabecera_mp4(ruta).creado is None


def test_archivo_que_no_es_mp4_no_falla(tmp_path: Path) -> None:
    ruta = tmp_path / "v.mp4"
    ruta.write_bytes(b"esto no es un video")
    cabecera = leer_cabecera_mp4(ruta)
    assert (cabecera.creado, cabecera.duracion_s) == (None, None)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no instalado")
def test_lee_la_cabecera_de_un_mp4_de_ffmpeg(tmp_path: Path) -> None:
    ruta = tmp_path / "v.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-metadata", "creation_time=2026-11-26T15:00:00Z",
            str(ruta),
        ],
        check=True,
    )  # fmt: skip

    cabecera = leer_cabecera_mp4(ruta)

    assert cabecera.creado == GRABADO
    assert cabecera.duracion_s == pytest.approx(4, abs=0.2)


# --- Servicio falso -------------------------------------------------------------------------


class ServicioFalso:
    """Responde como web-videos y anota lo que le piden."""

    def __init__(self, videos: dict[str, bytes], llave: str = LLAVE) -> None:
        self.videos = videos
        self.llave = llave
        self.descargas: list[str] = []
        self.cabeceras: list[httpx.Headers] = []

    def __call__(self, pedido: httpx.Request) -> httpx.Response:
        self.cabeceras.append(pedido.headers)
        if pedido.headers.get("X-API-Key") != self.llave:
            return httpx.Response(401, json={"detail": "llave"})
        if pedido.method == "GET" and pedido.url.path == "/api/videos":
            return httpx.Response(
                200,
                json=[
                    {"nombre": n, "tamano_bytes": len(b), "modificado": SUBIDO.isoformat()}
                    for n, b in self.videos.items()
                ],
            )
        if pedido.method == "POST" and pedido.url.path == "/api/videos/descargar-uno":
            nombre = httpx.Response(200, content=pedido.content).json()["nombre"]
            if nombre not in self.videos:
                return httpx.Response(404)
            self.descargas.append(nombre)
            return httpx.Response(200, content=self.videos[nombre])
        return httpx.Response(404)


def fuente(tmp_path: Path, servicio: ServicioFalso, llave: str = LLAVE) -> FuenteWebVideos:
    return FuenteWebVideos(URL, llave, tmp_path / "cache", httpx.MockTransport(servicio))


NOMBRE = "Reunión QA 1.mp4"
ID = "reunion-qa-1"


def test_obtener_arma_una_reunion_con_una_grabacion_y_sin_transcript(tmp_path: Path) -> None:
    reunion = fuente(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 1800)})).obtener(ID)

    assert reunion.registro.name == f"conferenceRecords/{ID}"
    assert reunion.registro.space == f"web-videos/{NOMBRE}"
    (grabacion,) = reunion.grabaciones.recordings
    assert grabacion.state == "FILE_GENERATED"
    assert grabacion.start_time == GRABADO
    assert grabacion.end_time == GRABADO + timedelta(minutes=30)
    assert reunion.entradas_transcript.transcript_entries == []
    assert reunion.participantes.participants == []


def test_sin_fecha_de_grabacion_usa_la_fecha_de_subida(tmp_path: Path) -> None:
    reunion = fuente(tmp_path, ServicioFalso({NOMBRE: mp4(None, 60)})).obtener(ID)
    assert reunion.grabaciones.recordings[0].start_time == SUBIDO


def test_manda_la_llave_y_salta_el_aviso_de_ngrok(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    fuente(tmp_path, servicio).listar()
    assert servicio.cabeceras[0]["X-API-Key"] == LLAVE
    assert servicio.cabeceras[0]["ngrok-skip-browser-warning"] == "1"


def test_descarga_una_sola_vez(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    f = fuente(tmp_path, servicio)

    reunion = f.obtener(ID)
    f.obtener(ID)
    f.descargar_video(ID, reunion.grabaciones.recordings[0], tmp_path / "video.mp4")

    assert servicio.descargas == [NOMBRE]
    assert (tmp_path / "video.mp4").read_bytes() == mp4(GRABADO, 60)


def test_si_el_video_cambia_se_vuelve_a_descargar(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    fuente(tmp_path, servicio).obtener(ID)
    # Borrado y subido de nuevo: otro tamaño.
    servicio.videos[NOMBRE] = mp4(GRABADO, 90) + _caja(b"free", bytes(16))

    reunion = fuente(tmp_path, servicio).obtener(ID)

    assert len(servicio.descargas) == 2
    assert reunion.grabaciones.recordings[0].end_time == GRABADO + timedelta(seconds=90)


def test_id_inexistente_lista_los_disponibles(tmp_path: Path) -> None:
    f = fuente(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 60)}))
    with pytest.raises(ReunionNoEncontrada, match="Disponibles: reunion-qa-1"):
        f.obtener("otra")


def test_dos_videos_con_el_mismo_id_se_rechazan(tmp_path: Path) -> None:
    servicio = ServicioFalso({"Reunión QA 1.mp4": mp4(GRABADO, 60), "reunion qa 1.mp4": b""})
    with pytest.raises(ReunionNoEncontrada, match="Varios videos"):
        fuente(tmp_path, servicio).obtener(ID)


def test_llave_incorrecta(tmp_path: Path) -> None:
    f = fuente(tmp_path, ServicioFalso({}), llave="otra")
    with pytest.raises(ErrorWebVideos, match="QA_WEB_VIDEOS_API_KEY"):
        f.listar()


def test_servicio_apagado(tmp_path: Path) -> None:
    def caido(pedido: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sin conexión", request=pedido)

    f = FuenteWebVideos(URL, LLAVE, tmp_path, httpx.MockTransport(caido))
    with pytest.raises(ErrorWebVideos, match="encendido"):
        f.listar()


def test_tunel_de_ngrok_apagado_no_se_confunde_con_video_inexistente(tmp_path: Path) -> None:
    def sin_tunel(pedido: httpx.Request) -> httpx.Response:
        return httpx.Response(404, headers={"Ngrok-Error-Code": "ERR_NGROK_3200"}, text="<html>")

    f = FuenteWebVideos(URL, LLAVE, tmp_path, httpx.MockTransport(sin_tunel))
    with pytest.raises(ErrorWebVideos, match="no está encendido"):
        f.listar()


def test_pagina_html_en_vez_de_json(tmp_path: Path) -> None:
    def html(pedido: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>aviso de ngrok</html>")

    f = FuenteWebVideos(URL, LLAVE, tmp_path, httpx.MockTransport(html))
    with pytest.raises(ErrorWebVideos, match="lista esperada"):
        f.listar()


# --- Con el pipeline y la CLI -------------------------------------------------------------


def test_ingerir_deja_el_video_y_un_transcript_vacio(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    datos = tmp_path / "datos"

    primera = pipeline.ingerir(fuente(tmp_path, servicio), ID, datos)
    segunda = pipeline.ingerir(fuente(tmp_path, servicio), ID, datos)

    carpeta = datos / "reuniones" / ID
    assert (carpeta / ARCHIVO_VIDEO).read_bytes() == mp4(GRABADO, 60)
    assert '"transcriptEntries": []' in (carpeta / ARCHIVO_TRANSCRIPT).read_text(encoding="utf-8")
    assert not primera.reuniones[0].sin_cambios
    assert segunda.reuniones[0].sin_cambios
    assert servicio.descargas == [NOMBRE]


runner = CliRunner()


def test_cli_videos_muestra_id_y_nombre(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    monkeypatch.setattr(cli, "crear_fuente", lambda modo, config: fuente(tmp_path, servicio))

    resultado = runner.invoke(app, ["videos"])

    assert resultado.exit_code == 0, resultado.output
    assert f"{ID}\t{NOMBRE}" in resultado.stdout


def test_cli_ingest_web_videos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path / "datos"))
    monkeypatch.setattr(cli, "crear_fuente", lambda modo, config: fuente(tmp_path, servicio))

    resultado = runner.invoke(app, ["ingest", "--modo", "web-videos", "--reunion", ID])

    assert resultado.exit_code == 0, resultado.output
    assert ARCHIVO_VIDEO in resultado.stdout


def test_cli_ingest_web_videos_sin_configurar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path))
    resultado = runner.invoke(app, ["ingest", "--modo", "web-videos", "--reunion", ID])
    assert resultado.exit_code == 2
    assert "QA_WEB_VIDEOS_URL" in resultado.stderr.upper()
