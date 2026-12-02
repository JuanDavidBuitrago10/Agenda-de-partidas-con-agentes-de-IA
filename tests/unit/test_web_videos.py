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

from qa_stories import cli, pipeline
from qa_stories.cli import app
from qa_stories.ingestion.base import TRANSCRIPT_FILE, VIDEO_FILE, MeetingNotFound
from qa_stories.ingestion.web_videos import (
    WebVideosError,
    WebVideosSource,
    id_from_name,
    read_mp4_header,
)

LLAVE = "llave-de-prueba"
URL = "https://videos.ejemplo"
GRABADO = datetime(2026, 11, 26, 15, 0, 0, tzinfo=UTC)
SUBIDO = datetime(2026, 11, 28, 9, 30, 0, tzinfo=UTC)
_EPOCA = datetime(1904, 1, 1, tzinfo=UTC)


def _caja(box_type: bytes, contenido: bytes) -> bytes:
    return struct.pack(">I", 8 + len(contenido)) + box_type + contenido


def mp4(created: datetime | None, seconds: int, version: int = 0) -> bytes:
    """Un MP4 mínimo: ``ftyp`` + ``moov/mvhd`` + ``mdat`` de relleno."""
    created_s = int((created - _EPOCA).total_seconds()) if created else 0
    timescale = 1000
    if version == 1:
        tiempos = struct.pack(">QQIQ", created_s, created_s, timescale, seconds * timescale)
    else:
        tiempos = struct.pack(">IIII", created_s, created_s, timescale, seconds * timescale)
    mvhd = _caja(b"mvhd", bytes([version, 0, 0, 0]) + tiempos + bytes(80))
    return (
        _caja(b"ftyp", b"isom\x00\x00\x02\x00isom")
        + _caja(b"mdat", b"\x00" * 64)
        + _caja(b"moov", mvhd)  # al final, como lo deja Meet sin "faststart"
    )


# --- id_desde_nombre -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "esperado"),
    [
        ("Reunión QA (PO) 1.mp4", "reunion-qa-po-1"),
        ("sprint_12 - refinamiento.mp4", "sprint-12-refinamiento"),
        ("  Año   Nuevo [final].MP4", "ano-nuevo-final"),
        ("clase.mp4", "clase"),
    ],
)
def test_id_desde_nombre(name: str, esperado: str) -> None:
    assert id_from_name(name) == esperado


# --- Cabecera mvhd ----------------------------------------------------------------------


@pytest.mark.parametrize("version", [0, 1])
def test_lee_fecha_y_duracion_de_mvhd(tmp_path: Path, version: int) -> None:
    path = tmp_path / "v.mp4"
    path.write_bytes(mp4(GRABADO, 3725, version))

    header = read_mp4_header(path)

    assert header.created == GRABADO
    assert header.duration_s == 3725


def test_fecha_cero_es_sin_fecha(tmp_path: Path) -> None:
    path = tmp_path / "v.mp4"
    path.write_bytes(mp4(None, 10))
    assert read_mp4_header(path).created is None


def test_archivo_que_no_es_mp4_no_falla(tmp_path: Path) -> None:
    path = tmp_path / "v.mp4"
    path.write_bytes(b"esto no es un video")
    header = read_mp4_header(path)
    assert (header.created, header.duration_s) == (None, None)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no instalado")
def test_lee_la_cabecera_de_un_mp4_de_ffmpeg(tmp_path: Path) -> None:
    path = tmp_path / "v.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-metadata", "creation_time=2026-11-26T15:00:00Z",
            str(path),
        ],
        check=True,
    )  # fmt: skip

    header = read_mp4_header(path)

    assert header.created == GRABADO
    assert header.duration_s == pytest.approx(4, abs=0.2)


# --- Servicio falso -------------------------------------------------------------------------


class ServicioFalso:
    """Responde como web-videos y anota lo que le piden."""

    def __init__(self, videos: dict[str, bytes], api_key: str = LLAVE) -> None:
        self.videos = videos
        self.api_key = api_key
        self.descargas: list[str] = []
        self.cabeceras: list[httpx.Headers] = []

    def __call__(self, pedido: httpx.Request) -> httpx.Response:
        self.cabeceras.append(pedido.headers)
        if pedido.headers.get("X-API-Key") != self.api_key:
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
            name = httpx.Response(200, content=pedido.content).json()["nombre"]
            if name not in self.videos:
                return httpx.Response(404)
            self.descargas.append(name)
            return httpx.Response(200, content=self.videos[name])
        return httpx.Response(404)


def fuente(tmp_path: Path, servicio: ServicioFalso, api_key: str = LLAVE) -> WebVideosSource:
    return WebVideosSource(URL, api_key, tmp_path / "cache", httpx.MockTransport(servicio))


NOMBRE = "Reunión QA 1.mp4"
ID = "reunion-qa-1"


def test_obtener_arma_una_reunion_con_una_grabacion_y_sin_transcript(tmp_path: Path) -> None:
    meeting = fuente(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 1800)})).fetch(ID)

    assert meeting.record.name == f"conferenceRecords/{ID}"
    assert meeting.record.space == f"web-videos/{NOMBRE}"
    (recording,) = meeting.recordings.recordings
    assert recording.state == "FILE_GENERATED"
    assert recording.start_time == GRABADO
    assert recording.end_time == GRABADO + timedelta(minutes=30)
    assert meeting.transcript_entries.transcript_entries == []
    assert meeting.participants.participants == []


def test_sin_fecha_de_grabacion_usa_la_fecha_de_subida(tmp_path: Path) -> None:
    meeting = fuente(tmp_path, ServicioFalso({NOMBRE: mp4(None, 60)})).fetch(ID)
    assert meeting.recordings.recordings[0].start_time == SUBIDO


def test_manda_la_llave_y_salta_el_aviso_de_ngrok(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    fuente(tmp_path, servicio).list_videos()
    assert servicio.cabeceras[0]["X-API-Key"] == LLAVE
    assert servicio.cabeceras[0]["ngrok-skip-browser-warning"] == "1"


def test_descarga_una_sola_vez(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    f = fuente(tmp_path, servicio)

    meeting = f.fetch(ID)
    f.fetch(ID)
    f.download_video(ID, meeting.recordings.recordings[0], tmp_path / "video.mp4")

    assert servicio.descargas == [NOMBRE]
    assert (tmp_path / "video.mp4").read_bytes() == mp4(GRABADO, 60)


def test_si_el_video_cambia_se_vuelve_a_descargar(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    fuente(tmp_path, servicio).fetch(ID)
    # Borrado y subido de nuevo: otro tamaño.
    servicio.videos[NOMBRE] = mp4(GRABADO, 90) + _caja(b"free", bytes(16))

    meeting = fuente(tmp_path, servicio).fetch(ID)

    assert len(servicio.descargas) == 2
    assert meeting.recordings.recordings[0].end_time == GRABADO + timedelta(seconds=90)


def test_id_inexistente_lista_los_disponibles(tmp_path: Path) -> None:
    f = fuente(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 60)}))
    with pytest.raises(MeetingNotFound, match="Disponibles: reunion-qa-1"):
        f.fetch("otra")


def test_dos_videos_con_el_mismo_id_se_rechazan(tmp_path: Path) -> None:
    servicio = ServicioFalso({"Reunión QA 1.mp4": mp4(GRABADO, 60), "reunion qa 1.mp4": b""})
    with pytest.raises(MeetingNotFound, match="Varios videos"):
        fuente(tmp_path, servicio).fetch(ID)


def test_llave_incorrecta(tmp_path: Path) -> None:
    f = fuente(tmp_path, ServicioFalso({}), api_key="otra")
    with pytest.raises(WebVideosError, match="QA_WEB_VIDEOS_API_KEY"):
        f.list_videos()


def test_servicio_apagado(tmp_path: Path) -> None:
    def caido(pedido: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sin conexión", request=pedido)

    f = WebVideosSource(URL, LLAVE, tmp_path, httpx.MockTransport(caido))
    with pytest.raises(WebVideosError, match="encendido"):
        f.list_videos()


def test_tunel_de_ngrok_apagado_no_se_confunde_con_video_inexistente(tmp_path: Path) -> None:
    def sin_tunel(pedido: httpx.Request) -> httpx.Response:
        return httpx.Response(404, headers={"Ngrok-Error-Code": "ERR_NGROK_3200"}, text="<html>")

    f = WebVideosSource(URL, LLAVE, tmp_path, httpx.MockTransport(sin_tunel))
    with pytest.raises(WebVideosError, match="no está encendido"):
        f.listar()


def test_pagina_html_en_vez_de_json(tmp_path: Path) -> None:
    def html(pedido: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>aviso de ngrok</html>")

    f = WebVideosSource(URL, LLAVE, tmp_path, httpx.MockTransport(html))
    with pytest.raises(WebVideosError, match="lista esperada"):
        f.list_videos()


# --- Con el pipeline y la CLI -------------------------------------------------------------


def test_ingerir_deja_el_video_y_un_transcript_vacio(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    data = tmp_path / "datos"

    primera = pipeline.ingerir(fuente(tmp_path, servicio), ID, data)
    segunda = pipeline.ingerir(fuente(tmp_path, servicio), ID, data)

    folder = data / "meetings" / ID
    assert (folder / VIDEO_FILE).read_bytes() == mp4(GRABADO, 60)
    assert '"transcriptEntries": []' in (folder / TRANSCRIPT_FILE).read_text(encoding="utf-8")
    assert not primera.reuniones[0].sin_cambios
    assert segunda.reuniones[0].sin_cambios
    assert servicio.descargas == [NOMBRE]


runner = CliRunner()


def test_cli_videos_muestra_id_y_nombre(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    monkeypatch.setattr(cli, "create_source", lambda modo, config: fuente(tmp_path, servicio))

    result = runner.invoke(app, ["videos"])

    assert result.exit_code == 0, result.output
    assert f"{ID}\t{NOMBRE}" in result.stdout


def test_cli_ingest_web_videos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path / "datos"))
    monkeypatch.setattr(cli, "create_source", lambda modo, config: fuente(tmp_path, servicio))

    result = runner.invoke(app, ["ingest", "--modo", "web-videos", "--reunion", ID])

    assert result.exit_code == 0, result.output
    assert VIDEO_FILE in result.stdout


def test_cli_ingest_web_videos_sin_configurar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path))
    result = runner.invoke(app, ["ingest", "--modo", "web-videos", "--reunion", ID])
    assert result.exit_code == 2
    assert "QA_WEB_VIDEOS_URL" in result.stderr.upper()
