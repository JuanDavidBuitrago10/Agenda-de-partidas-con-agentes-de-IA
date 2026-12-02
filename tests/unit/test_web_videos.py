"""Fuente web-videos: listar y descargar del servicio de videos (RF-01 a RF-03).

Sin red: el servicio se simula con ``httpx.MockTransport`` y los MP4 son
bytes armados a mano con solo las cajas que importan (``ftyp`` y
``moov/mvhd``). Una prueba con ffmpeg confirma que la cabecera se lee igual en
un MP4 de verdad.
"""

import hashlib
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
    is_video_id,
    read_mp4_header,
    video_id,
)

LLAVE = "llave-de-prueba"
URL = "https://videos.ejemplo"
GRABADO = datetime(2026, 11, 26, 15, 0, 0, tzinfo=UTC)
SUBIDO = datetime(2026, 11, 28, 9, 30, 0, tzinfo=UTC)
_EPOCA = datetime(1904, 1, 1, tzinfo=UTC)


def _caja(box_type: bytes, content: bytes) -> bytes:
    return struct.pack(">I", 8 + len(content)) + box_type + content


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


# --- Video IDs ---------------------------------------------------------------------


def test_video_id_is_a_short_content_checksum() -> None:
    checksum = hashlib.sha256(b"video").hexdigest()
    assert video_id(checksum) == "vid-" + checksum[:12]
    assert is_video_id(video_id(checksum))
    assert not is_video_id("reunion-qa-1")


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


def source(tmp_path: Path, servicio: ServicioFalso, api_key: str = LLAVE) -> WebVideosSource:
    return WebVideosSource(URL, api_key, tmp_path / "cache", httpx.MockTransport(servicio))


NOMBRE = "Reunión QA 1.mp4"


def expected_id(content: bytes) -> str:
    return video_id(hashlib.sha256(content).hexdigest())


ID = expected_id(mp4(GRABADO, 60))


def test_resolve_by_name_downloads_once_and_returns_the_checksum_id(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    f = source(tmp_path, servicio)

    assert f.resolve(NOMBRE) == ID
    assert f.resolve(NOMBRE) == ID
    assert f.resolve(ID) == ID
    assert servicio.descargas == [NOMBRE]


def test_fetch_builds_one_recording_without_transcript_and_keeps_the_name(
    tmp_path: Path,
) -> None:
    f = source(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 1800)}))
    meeting_id = f.resolve(NOMBRE)

    meeting = f.fetch(meeting_id)

    assert meeting.record.name == f"conferenceRecords/{meeting_id}"
    assert meeting.record.space == f"web-videos/{NOMBRE}"
    (recording,) = meeting.recordings.recordings
    assert recording.state == "FILE_GENERATED"
    assert recording.start_time == GRABADO
    assert recording.end_time == GRABADO + timedelta(minutes=30)
    assert meeting.transcript_entries.transcript_entries == []
    assert meeting.participants.participants == []


def test_without_recording_date_uses_the_upload_date(tmp_path: Path) -> None:
    f = source(tmp_path, ServicioFalso({NOMBRE: mp4(None, 60)}))
    meeting = f.fetch(f.resolve(NOMBRE))
    assert meeting.recordings.recordings[0].start_time == SUBIDO


def test_sends_the_key_and_skips_the_ngrok_warning(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    source(tmp_path, servicio).list_videos()
    assert servicio.cabeceras[0]["X-API-Key"] == LLAVE
    assert servicio.cabeceras[0]["ngrok-skip-browser-warning"] == "1"


def test_same_video_under_two_names_is_one_meeting(tmp_path: Path) -> None:
    content = mp4(GRABADO, 60)
    f = source(tmp_path, ServicioFalso({NOMBRE: content, "copia.mp4": content}))
    assert f.resolve(NOMBRE) == f.resolve("copia.mp4") == ID


def test_renaming_the_video_keeps_its_id(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    first = source(tmp_path, servicio).resolve(NOMBRE)
    servicio.videos = {"Refinamiento sprint 12.mp4": servicio.videos.pop(NOMBRE)}

    assert source(tmp_path, servicio).resolve("Refinamiento sprint 12.mp4") == first


def test_a_new_upload_is_a_new_meeting(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    first = source(tmp_path, servicio).resolve(NOMBRE)
    # Deleted and uploaded again with other content.
    servicio.videos[NOMBRE] = mp4(GRABADO, 90) + _caja(b"free", bytes(16))

    second = source(tmp_path, servicio).resolve(NOMBRE)

    assert second != first
    assert len(servicio.descargas) == 2


def test_downloaded_meeting_works_with_the_service_off(tmp_path: Path) -> None:
    source(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 60)})).resolve(NOMBRE)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sin conexión", request=request)

    offline = WebVideosSource(URL, LLAVE, tmp_path / "cache", httpx.MockTransport(down))
    meeting = offline.fetch(ID)
    offline.download_video(ID, meeting.recordings.recordings[0], tmp_path / "video.mp4")

    assert (tmp_path / "video.mp4").read_bytes() == mp4(GRABADO, 60)
    assert (
        offline.video_fingerprint(ID, meeting.recordings.recordings[0])
        == hashlib.sha256(mp4(GRABADO, 60)).hexdigest()
    )


def test_unknown_name_lists_the_available_ones(tmp_path: Path) -> None:
    f = source(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 60)}))
    with pytest.raises(MeetingNotFound, match="Reunión QA 1.mp4"):
        f.resolve("otra.mp4")


def test_unknown_id_explains_how_to_ingest_by_name(tmp_path: Path) -> None:
    f = source(tmp_path, ServicioFalso({NOMBRE: mp4(GRABADO, 60)}))
    with pytest.raises(MeetingNotFound, match="qa videos"):
        f.fetch("vid-000000000000")


def test_llave_incorrecta(tmp_path: Path) -> None:
    f = source(tmp_path, ServicioFalso({}), api_key="otra")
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
        f.list_videos()


def test_pagina_html_en_vez_de_json(tmp_path: Path) -> None:
    def html(pedido: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>aviso de ngrok</html>")

    f = WebVideosSource(URL, LLAVE, tmp_path, httpx.MockTransport(html))
    with pytest.raises(WebVideosError, match="lista esperada"):
        f.list_videos()


# --- Con el pipeline y la CLI -------------------------------------------------------------


def test_ingest_leaves_the_video_and_an_empty_transcript(tmp_path: Path) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    data = tmp_path / "datos"
    meeting_id = source(tmp_path, servicio).resolve(NOMBRE)

    first = pipeline.ingest(source(tmp_path, servicio), meeting_id, data)
    second = pipeline.ingest(source(tmp_path, servicio), meeting_id, data)

    folder = data / "meetings" / meeting_id
    assert (folder / VIDEO_FILE).read_bytes() == mp4(GRABADO, 60)
    assert '"transcriptEntries": []' in (folder / TRANSCRIPT_FILE).read_text(encoding="utf-8")
    assert not first.meetings[0].unchanged
    assert second.meetings[0].unchanged
    assert servicio.descargas == [NOMBRE]


runner = CliRunner()


def test_cli_videos_shows_the_id_once_ingested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path / "datos"))
    monkeypatch.setattr(cli, "create_source", lambda mode, config: source(tmp_path, servicio))

    before = runner.invoke(app, ["videos"])
    runner.invoke(app, ["ingest", "--modo", "web-videos", "--reunion", NOMBRE])
    after = runner.invoke(app, ["videos"])

    assert f"(sin ingerir)\t{NOMBRE}" in before.stdout
    assert f"{ID}\t{NOMBRE}" in after.stdout


def test_cli_ingest_by_name_prints_the_meeting_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    servicio = ServicioFalso({NOMBRE: mp4(GRABADO, 60)})
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path / "datos"))
    monkeypatch.setattr(cli, "create_source", lambda mode, config: source(tmp_path, servicio))

    result = runner.invoke(app, ["ingest", "--modo", "web-videos", "--reunion", NOMBRE])

    assert result.exit_code == 0, result.output
    assert f"→ reunión {ID}" in result.stdout
    assert VIDEO_FILE in result.stdout


def test_cli_ingest_web_videos_sin_configurar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DIR_DATOS", str(tmp_path))
    result = runner.invoke(app, ["ingest", "--modo", "web-videos", "--reunion", ID])
    assert result.exit_code == 2
    assert "QA_WEB_VIDEOS_URL" in result.stderr.upper()
