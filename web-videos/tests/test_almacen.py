import io
import zipfile
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import pytest

from tests.conftest import MP4
from web_videos.almacen import (
    Almacen,
    InfoVideo,
    NoEsMp4,
    NombreInvalido,
    VideoDuplicado,
    VideoEnUso,
    VideoMuyGrande,
    VideoNoEncontrado,
    validar_nombre,
)


async def _partes(datos: bytes, tamano: int = 100) -> AsyncIterator[bytes]:
    for i in range(0, len(datos), tamano):
        yield datos[i : i + tamano]


def _guardar(almacen: Almacen, nombre: str, datos: bytes) -> InfoVideo:
    async def guardar() -> InfoVideo:
        return await almacen.guardar(nombre, _partes(datos))

    return anyio.run(guardar)


@pytest.fixture
def almacen(tmp_path: Path) -> Almacen:
    return Almacen(tmp_path / "almacen", max_bytes=10_000)


@pytest.mark.parametrize(
    "nombre", ["clase 1.mp4", "Reunión_ñandú-(2).MP4", "a.b.mp4", "video [final].mp4"]
)
def test_acepta_nombres_normales(nombre: str) -> None:
    assert validar_nombre(nombre) == nombre


@pytest.mark.parametrize(
    "nombre",
    [
        "",
        "video.mov",
        "../secreto.mp4",
        "carpeta/video.mp4",
        "carpeta\\video.mp4",
        ".oculto.mp4",
        "CON.mp4",
        "com1.mp4",
        "a" * 300 + ".mp4",
        "video.mp4\x00.txt",
    ],
)
def test_rechaza_nombres_peligrosos_o_invalidos(nombre: str) -> None:
    with pytest.raises(NombreInvalido):
        validar_nombre(nombre)


def test_guarda_y_lista_un_video(almacen: Almacen) -> None:
    info = _guardar(almacen, "clase.mp4", MP4)

    assert info.nombre == "clase.mp4"
    assert info.tamano_bytes == len(MP4)
    assert (almacen.directorio / "clase.mp4").read_bytes() == MP4
    assert [v.nombre for v in almacen.listar()] == ["clase.mp4"]


def test_rechaza_un_nombre_que_ya_existe_sin_tocar_el_original(almacen: Almacen) -> None:
    _guardar(almacen, "clase.mp4", MP4)

    with pytest.raises(VideoDuplicado):
        _guardar(almacen, "clase.mp4", MP4 + b"otro contenido")

    assert (almacen.directorio / "clase.mp4").read_bytes() == MP4


def test_rechaza_un_video_que_supera_el_maximo_y_no_deja_restos(almacen: Almacen) -> None:
    with pytest.raises(VideoMuyGrande):
        _guardar(almacen, "grande.mp4", MP4 + b"\x00" * 20_000)

    assert almacen.listar() == []
    assert list((almacen.directorio / ".subiendo").iterdir()) == []


@pytest.mark.parametrize("contenido", [b"", b"esto no es un video", b"\x00" * 50])
def test_rechaza_contenido_que_no_es_mp4(almacen: Almacen, contenido: bytes) -> None:
    with pytest.raises(NoEsMp4):
        _guardar(almacen, "falso.mp4", contenido)

    assert almacen.listar() == []


def test_la_lista_ignora_archivos_que_no_son_mp4_y_las_subidas_a_medias(almacen: Almacen) -> None:
    _guardar(almacen, "b.mp4", MP4)
    _guardar(almacen, "a.mp4", MP4)
    (almacen.directorio / "notas.txt").write_text("hola")
    (almacen.directorio / ".subiendo" / "x.parcial").write_bytes(MP4)

    assert [v.nombre for v in almacen.listar()] == ["a.mp4", "b.mp4"]


def test_al_iniciar_borra_subidas_que_quedaron_a_medias(tmp_path: Path) -> None:
    resto = tmp_path / "almacen" / ".subiendo" / "viejo.parcial"
    resto.parent.mkdir(parents=True)
    resto.write_bytes(b"medio video")

    Almacen(tmp_path / "almacen", max_bytes=10_000)

    assert not resto.exists()


def test_el_zip_contiene_los_videos_pedidos_sin_repetir(almacen: Almacen) -> None:
    _guardar(almacen, "a.mp4", MP4)
    _guardar(almacen, "b.mp4", MP4 + b"b")
    _guardar(almacen, "c.mp4", MP4 + b"c")

    datos = b"".join(almacen.zip_en_flujo(["a.mp4", "c.mp4", "a.mp4"]))

    with zipfile.ZipFile(io.BytesIO(datos)) as zf:
        assert zf.namelist() == ["a.mp4", "c.mp4"]
        assert zf.read("c.mp4") == MP4 + b"c"
        assert zf.testzip() is None


def test_el_zip_falla_antes_de_empezar_si_un_nombre_no_existe(almacen: Almacen) -> None:
    _guardar(almacen, "a.mp4", MP4)

    with pytest.raises(VideoNoEncontrado):
        almacen.zip_en_flujo(["a.mp4", "no-existe.mp4"])


def test_eliminar_un_video_en_uso_se_informa_como_en_uso(
    almacen: Almacen, monkeypatch: pytest.MonkeyPatch
) -> None:
    _guardar(almacen, "a.mp4", MP4)

    def bloqueado(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("archivo abierto por otro proceso")

    monkeypatch.setattr(Path, "unlink", bloqueado)

    with pytest.raises(VideoEnUso):
        almacen.eliminar("a.mp4")
