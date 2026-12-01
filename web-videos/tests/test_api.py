import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from typer.testing import CliRunner

from tests.conftest import LLAVE, MP4
from web_videos.app import crear_app
from web_videos.cli import app as cli
from web_videos.config import Configuracion, ErrorConfiguracion


def _subir(cliente: TestClient, nombre: str, datos: bytes = MP4) -> int:
    return cliente.put(f"/api/videos/{nombre}", content=datos).status_code


# --- Seguridad ----------------------------------------------------------------


@pytest.mark.parametrize("cabeceras", [{}, {"X-API-Key": "llave-equivocada"}])
@pytest.mark.parametrize(
    ("metodo", "ruta"),
    [
        ("GET", "/api/videos"),
        ("GET", "/api/videos/descargar-todo"),
        ("POST", "/api/videos/descargar"),
        ("POST", "/api/videos/descargar-uno"),
        ("POST", "/api/videos/eliminar"),
        ("PUT", "/api/videos/a.mp4"),
    ],
)
def test_toda_la_api_exige_la_llave(
    config: Configuracion, cabeceras: dict[str, str], metodo: str, ruta: str
) -> None:
    # Con un cuerpo válido: el 401 tiene que salir por la llave, no por el cuerpo.
    cuerpo = MP4 if metodo == "PUT" else b'{"nombre": "a.mp4", "nombres": ["a.mp4"]}'
    with TestClient(crear_app(config)) as cliente:
        respuesta = cliente.request(metodo, ruta, headers=cabeceras, content=cuerpo)

    assert respuesta.status_code == 401
    assert list(config.dir_almacen.glob("*.mp4")) == []


def test_la_web_de_subida_carga_sin_llave(config: Configuracion) -> None:
    with TestClient(crear_app(config)) as cliente:
        respuesta = cliente.get("/")

    assert respuesta.status_code == 200
    assert "Subir videos" in respuesta.text


@pytest.mark.parametrize("llave", [None, "", "corta"])
def test_no_arranca_sin_una_llave_suficiente(tmp_path: Path, llave: str | None) -> None:
    config = Configuracion(
        _env_file=None,  # type: ignore[call-arg]
        api_key=SecretStr(llave) if llave is not None else None,
        dir_almacen=tmp_path,
    )
    with pytest.raises(ErrorConfiguracion):
        crear_app(config)


# --- Subida -------------------------------------------------------------------


def test_sube_un_video_y_aparece_en_la_lista(cliente: TestClient) -> None:
    respuesta = cliente.put("/api/videos/clase 1.mp4", content=MP4)

    assert respuesta.status_code == 201
    assert respuesta.json()["nombre"] == "clase 1.mp4"
    lista = cliente.get("/api/videos").json()
    assert [(v["nombre"], v["tamano_bytes"]) for v in lista] == [("clase 1.mp4", len(MP4))]


def test_rechaza_un_nombre_duplicado_con_409(cliente: TestClient) -> None:
    assert _subir(cliente, "clase.mp4") == 201

    respuesta = cliente.put("/api/videos/clase.mp4", content=MP4)

    assert respuesta.status_code == 409
    assert "Ya existe" in respuesta.json()["detail"]


def test_rechaza_un_video_mas_grande_que_el_maximo_con_413(cliente: TestClient) -> None:
    # La configuración de pruebas permite 1 MB.
    assert _subir(cliente, "grande.mp4", MP4 + b"\x00" * (1024 * 1024)) == 413
    assert cliente.get("/api/videos").json() == []


def test_rechaza_contenido_que_no_es_mp4_con_415(cliente: TestClient) -> None:
    assert _subir(cliente, "falso.mp4", b"<html>no soy un video</html>") == 415


def test_rechaza_un_nombre_invalido_con_400(cliente: TestClient) -> None:
    assert _subir(cliente, "video.avi") == 400
    assert _subir(cliente, "nombre con \\ barra.mp4") == 400


def test_un_nombre_con_ruta_no_escribe_fuera_del_almacen(
    cliente: TestClient, config: Configuracion
) -> None:
    # El enrutador ni siquiera llega a la API (responde 4xx); lo importante es que no escribe.
    assert 400 <= _subir(cliente, "..%2Fsecreto.mp4") < 500
    assert not (config.dir_almacen.parent / "secreto.mp4").exists()
    assert cliente.get("/api/videos").json() == []


# --- Descarga -----------------------------------------------------------------


def test_descarga_un_video_por_nombre(cliente: TestClient) -> None:
    _subir(cliente, "Reunión.mp4")

    respuesta = cliente.post("/api/videos/descargar-uno", json={"nombre": "Reunión.mp4"})

    assert respuesta.status_code == 200
    assert respuesta.content == MP4
    assert respuesta.headers["content-type"] == "video/mp4"
    assert "attachment" in respuesta.headers["content-disposition"]


def test_descargar_un_video_que_no_existe_da_404(cliente: TestClient) -> None:
    respuesta = cliente.post("/api/videos/descargar-uno", json={"nombre": "nada.mp4"})

    assert respuesta.status_code == 404


def test_descarga_todos_los_videos_en_un_zip(cliente: TestClient) -> None:
    _subir(cliente, "a.mp4", MP4 + b"a")
    _subir(cliente, "b.mp4", MP4 + b"b")

    respuesta = cliente.get("/api/videos/descargar-todo")

    assert respuesta.status_code == 200
    assert respuesta.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(respuesta.content)) as zf:
        assert sorted(zf.namelist()) == ["a.mp4", "b.mp4"]
        assert zf.read("b.mp4") == MP4 + b"b"


def test_descarga_solo_los_videos_pedidos_en_un_zip(cliente: TestClient) -> None:
    for nombre in ("a.mp4", "b.mp4", "c.mp4"):
        _subir(cliente, nombre)

    respuesta = cliente.post("/api/videos/descargar", json={"nombres": ["a.mp4", "c.mp4"]})

    assert respuesta.status_code == 200
    with zipfile.ZipFile(io.BytesIO(respuesta.content)) as zf:
        assert zf.namelist() == ["a.mp4", "c.mp4"]


def test_el_zip_con_un_nombre_inexistente_da_404(cliente: TestClient) -> None:
    _subir(cliente, "a.mp4")

    respuesta = cliente.post("/api/videos/descargar", json={"nombres": ["a.mp4", "x.mp4"]})

    assert respuesta.status_code == 404


def test_descargar_todo_sin_videos_da_404(cliente: TestClient) -> None:
    assert cliente.get("/api/videos/descargar-todo").status_code == 404


@pytest.mark.parametrize(
    ("ruta", "cuerpo"),
    [
        ("/api/videos/descargar", {}),
        ("/api/videos/descargar", {"nombres": []}),
        ("/api/videos/descargar", {"nombres": "a.mp4"}),
        ("/api/videos/descargar", {"nombres": ["a.mp4"], "extra": 1}),
        ("/api/videos/descargar-uno", {}),
        ("/api/videos/descargar-uno", {"name": "a.mp4"}),
        ("/api/videos/descargar-uno", {"nombre": ["a.mp4"]}),
        ("/api/videos/eliminar", {"nombre": "a.mp4", "forzar": True}),
    ],
)
def test_un_cuerpo_json_mal_formado_da_422(
    cliente: TestClient, ruta: str, cuerpo: dict[str, object]
) -> None:
    _subir(cliente, "a.mp4")

    assert cliente.post(ruta, json=cuerpo).status_code == 422
    assert [v["nombre"] for v in cliente.get("/api/videos").json()] == ["a.mp4"]


def test_un_cuerpo_que_no_es_json_da_422(cliente: TestClient) -> None:
    respuesta = cliente.post(
        "/api/videos/descargar-uno",
        content=b"nombre=a.mp4",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    assert respuesta.status_code == 422


def test_las_rutas_viejas_con_el_nombre_en_la_url_ya_no_existen(cliente: TestClient) -> None:
    _subir(cliente, "a.mp4")

    assert cliente.get("/api/videos/a.mp4").status_code in (404, 405)
    assert cliente.delete("/api/videos/a.mp4").status_code == 405
    assert [v["nombre"] for v in cliente.get("/api/videos").json()] == ["a.mp4"]


# --- Comando generar-llave ----------------------------------------------------


def test_generar_llave_crea_el_env_desde_el_ejemplo(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("VIDEOS_API_KEY=\nVIDEOS_PUERTO=8001\n")

    resultado = CliRunner().invoke(cli, ["generar-llave"])

    assert resultado.exit_code == 0
    contenido = (tmp_path / ".env").read_text()
    assert "VIDEOS_PUERTO=8001" in contenido
    llave = Configuracion().requerir_llave()
    assert llave in resultado.output
    assert llave != LLAVE


def test_generar_llave_no_reemplaza_una_existente_sin_forzar(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("VIDEOS_API_KEY=ya-existe\n")

    resultado = CliRunner().invoke(cli, ["generar-llave"])
    assert resultado.exit_code == 1
    assert (tmp_path / ".env").read_text() == "VIDEOS_API_KEY=ya-existe\n"

    resultado = CliRunner().invoke(cli, ["generar-llave", "--forzar"])
    assert resultado.exit_code == 0
    assert "ya-existe" not in (tmp_path / ".env").read_text()


# --- Eliminación --------------------------------------------------------------


def test_elimina_un_video_por_nombre(cliente: TestClient, config: Configuracion) -> None:
    _subir(cliente, "a.mp4")
    _subir(cliente, "b.mp4")

    respuesta = cliente.post("/api/videos/eliminar", json={"nombre": "a.mp4"})

    assert respuesta.status_code == 204
    assert [v["nombre"] for v in cliente.get("/api/videos").json()] == ["b.mp4"]
    assert not (config.dir_almacen / "a.mp4").exists()
    respuesta = cliente.post("/api/videos/descargar-uno", json={"nombre": "a.mp4"})
    assert respuesta.status_code == 404


def test_eliminar_un_video_que_no_existe_da_404(cliente: TestClient) -> None:
    assert cliente.post("/api/videos/eliminar", json={"nombre": "nada.mp4"}).status_code == 404


def test_eliminar_con_nombre_invalido_da_400(cliente: TestClient) -> None:
    assert cliente.post("/api/videos/eliminar", json={"nombre": "video.avi"}).status_code == 400
    assert cliente.post("/api/videos/eliminar", json={"nombre": "../a.mp4"}).status_code == 400


def test_tras_eliminar_se_puede_volver_a_subir_el_mismo_nombre(cliente: TestClient) -> None:
    _subir(cliente, "a.mp4")
    cliente.post("/api/videos/eliminar", json={"nombre": "a.mp4"})

    assert _subir(cliente, "a.mp4") == 201
