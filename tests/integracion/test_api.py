"""RF-11 y RF-12: API HTTP y web, contra Postgres (base de pruebas) con modelo falso."""

import json
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from tests.conftest import RAIZ
from tests.unit.clientes_falsos import ModeloGuionado, pedir
from tests.unit.embeddings_falsos import EmbeddingsFalsos

from qa_historias.api import Servicios, crear_app
from qa_historias.config import Configuracion
from qa_historias.persistencia.db import conectar

pytestmark = pytest.mark.db


def crear_cliente_http(
    url_pruebas: str, dir_datos: Path, modelo: ModeloGuionado | None = None
) -> TestClient:
    config = Configuracion(
        dir_datos=dir_datos,
        dir_web=RAIZ / "web",
        modelo_qa="modelo-de-prueba",  # type: ignore[call-arg]
        # Sin reintentos: el modelo guionado no repite respuestas (los reintentos
        # tienen su propia prueba unitaria).
        max_reintentos_llm=0,  # type: ignore[call-arg]
    )
    servicios = Servicios(
        config,
        fabrica_conexion=lambda: conectar(url_pruebas),
        fabrica_modelo=lambda: modelo or ModeloGuionado(),
        fabrica_embeddings=EmbeddingsFalsos,
    )
    return TestClient(crear_app(servicios))


@pytest.fixture
def http(url_pruebas: str, base_con_sim_2611: Path) -> TestClient:
    return crear_cliente_http(url_pruebas, base_con_sim_2611)


def eventos_sse(texto: str) -> list[tuple[str, Any]]:
    eventos = []
    for bloque in texto.strip().split("\n\n"):
        lineas = dict(linea.split(": ", 1) for linea in bloque.splitlines())
        eventos.append((lineas["event"], json.loads(lineas["data"])))
    return eventos


# --- Historias y reuniones ---------------------------------------------------------------------


def test_listar_historias(http: TestClient) -> None:
    respuesta = http.get("/historias")
    assert respuesta.status_code == 200
    assert [h["id"] for h in respuesta.json()] == ["HU-18", "HU-20", "HU-21"]


def test_detalle_de_historia(http: TestClient) -> None:
    detalle = http.get("/historias/HU-18").json()
    assert detalle["titulo"] == "Recuperar contraseña"
    [registro] = detalle["registros"]
    assert registro["reunion_id"] == "sim-2611"
    assert len(registro["registro"]["segmentos"]) == 2
    assert {c["frame"] for c in detalle["capturas"]} == {
        "frames/sim-2611/0105.png",
        "frames/sim-2611/0220.png",
    }


def test_historia_inexistente(http: TestClient) -> None:
    assert http.get("/historias/HU-404").status_code == 404


def test_listar_reuniones(http: TestClient) -> None:
    [reunion] = http.get("/reuniones").json()
    assert reunion["id"] == "sim-2611"
    assert reunion["historias"] == ["HU-18", "HU-20", "HU-21"]
    assert reunion["participantes"] == ["Andrés", "Camila", "Laura"]
    assert reunion["tiene_video"] is False


def test_video_inexistente(http: TestClient) -> None:
    assert http.get("/reuniones/sim-2611/video").status_code == 404


def test_video_existente(
    url_pruebas: str, conexion: psycopg.Connection[tuple[Any, ...]], base_con_sim_2611: Path
) -> None:
    (base_con_sim_2611 / "reuniones" / "sim-2611" / "video.mp4").write_bytes(b"mp4 falso")
    with conexion.transaction():
        conexion.execute(
            "UPDATE reuniones SET ruta_video = 'reuniones/sim-2611/video.mp4' WHERE id = 'sim-2611'"
        )
    http = crear_cliente_http(url_pruebas, base_con_sim_2611)
    respuesta = http.get("/reuniones/sim-2611/video")
    assert respuesta.status_code == 200
    assert respuesta.headers["content-type"] == "video/mp4"


def test_video_no_sale_de_la_carpeta_de_datos(
    url_pruebas: str, conexion: psycopg.Connection[tuple[Any, ...]], base_con_sim_2611: Path
) -> None:
    with conexion.transaction():
        conexion.execute(
            "UPDATE reuniones SET ruta_video = '../../pyproject.toml' WHERE id = 'sim-2611'"
        )
    http = crear_cliente_http(url_pruebas, base_con_sim_2611)
    assert http.get("/reuniones/sim-2611/video").status_code == 404


# --- Chat ------------------------------------------------------------------------------------


def test_chat_en_streaming_y_conversacion_guardada(
    url_pruebas: str, base_con_sim_2611: Path
) -> None:
    modelo = ModeloGuionado(
        [pedir("obtener_historia", {"historia_id": "HU-21"})],
        "Hasta 50.000 filas (reunión sim-2611, min 13:05).",
    )
    http = crear_cliente_http(url_pruebas, base_con_sim_2611, modelo)

    respuesta = http.post("/chat", json={"mensaje": "¿Límite de filas?"})
    assert respuesta.status_code == 200
    assert respuesta.headers["content-type"].startswith("text/event-stream")
    eventos = eventos_sse(respuesta.text)
    tipos = [e[0] for e in eventos]
    assert tipos[0] == "conversacion"
    assert "herramienta" in tipos
    assert tipos.count("texto") > 1  # llegó en trozos
    assert tipos[-1] == "fin"
    fin = eventos[-1][1]
    assert fin["texto"] == "Hasta 50.000 filas (reunión sim-2611, min 13:05)."
    assert fin["herramientas"][0]["nombre"] == "obtener_historia"

    # La conversación quedó guardada, con las herramientas junto a la respuesta.
    conversacion_id = eventos[0][1]["id"]
    guardada = http.get(f"/conversaciones/{conversacion_id}").json()
    assert [m["rol"] for m in guardada["mensajes"]] == ["usuario", "asistente"]
    assert guardada["mensajes"][1]["herramientas"][0]["argumentos"] == {"historia_id": "HU-21"}
    assert guardada["mensajes"][1]["herramientas"][0]["resultados"] == 1


def test_chat_continua_una_conversacion(url_pruebas: str, base_con_sim_2611: Path) -> None:
    modelo = ModeloGuionado("Primera.", "Segunda.")
    http = crear_cliente_http(url_pruebas, base_con_sim_2611, modelo)
    primera = eventos_sse(http.post("/chat", json={"mensaje": "uno"}).text)
    conversacion_id = primera[0][1]["id"]

    http.post("/chat", json={"mensaje": "dos", "conversacion_id": conversacion_id})

    # El segundo turno le llegó al modelo con el historial.
    contenidos = [m.content for m in modelo.llamadas[1][1:]]
    assert contenidos == ["uno", "Primera.", "dos"]
    guardada = http.get(f"/conversaciones/{conversacion_id}").json()
    assert [m["texto"] for m in guardada["mensajes"]] == ["uno", "Primera.", "dos", "Segunda."]


def test_lista_de_conversaciones_para_retomarlas(
    url_pruebas: str, conexion: psycopg.Connection[tuple[Any, ...]], base_con_sim_2611: Path
) -> None:
    from qa_historias.persistencia import repositorios

    vacia = repositorios.crear_conversacion(conexion)  # sin mensajes: no se lista
    http = crear_cliente_http(
        url_pruebas, base_con_sim_2611, ModeloGuionado("Uno.", "Dos.", "Tres.")
    )
    primera = eventos_sse(http.post("/chat", json={"mensaje": "¿Primera pregunta?"}).text)
    segunda = eventos_sse(http.post("/chat", json={"mensaje": "¿Segunda pregunta?"}).text)
    # Retomar la primera la vuelve la más reciente.
    http.post("/chat", json={"mensaje": "¿Y algo más?", "conversacion_id": primera[0][1]["id"]})

    lista = http.get("/conversaciones").json()
    assert [c["id"] for c in lista] == [primera[0][1]["id"], segunda[0][1]["id"]]
    assert str(vacia) not in {c["id"] for c in lista}
    assert lista[0]["titulo"] == "¿Primera pregunta?"  # el título es la primera pregunta
    assert (lista[0]["mensajes"], lista[1]["mensajes"]) == (4, 2)
    assert lista[0]["actualizada_en"] >= lista[1]["actualizada_en"]
    assert http.get("/conversaciones", params={"limite": 1}).json()[0]["id"] == lista[0]["id"]
    assert http.get("/conversaciones", params={"limite": 0}).status_code == 422


def test_chat_con_conversacion_inexistente(http: TestClient) -> None:
    respuesta = http.post(
        "/chat",
        json={"mensaje": "hola", "conversacion_id": "00000000-0000-0000-0000-000000000000"},
    )
    assert respuesta.status_code == 404


def test_chat_valida_la_entrada(http: TestClient) -> None:
    assert http.post("/chat", json={"mensaje": ""}).status_code == 422


def test_chat_error_del_modelo_viaja_como_evento(url_pruebas: str, base_con_sim_2611: Path) -> None:
    import httpx
    import openai

    caido = openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    http = crear_cliente_http(url_pruebas, base_con_sim_2611, ModeloGuionado(caido))
    eventos = eventos_sse(http.post("/chat", json={"mensaje": "hola"}).text)
    assert eventos[-1][0] == "error"
    assert eventos[-1][1]["mensaje"].startswith("Falló la llamada al modelo del agente de QA")
    guardada = http.get(f"/conversaciones/{eventos[0][1]['id']}").json()
    assert guardada["mensajes"][1]["texto"].startswith("[Error]")


def test_conversacion_inexistente(http: TestClient) -> None:
    assert http.get("/conversaciones/00000000-0000-0000-0000-000000000000").status_code == 404


# --- OpenAPI y web --------------------------------------------------------------------------


def test_documentacion_openapi(http: TestClient) -> None:
    assert http.get("/docs").status_code == 200
    rutas = http.get("/openapi.json").json()["paths"]
    for ruta in [
        "/historias",
        "/historias/{historia_id}",
        "/reuniones",
        "/conversaciones",
        "/chat",
        "/conversaciones/{conversacion_id}",
    ]:
        assert ruta in rutas


def test_sirve_la_web(http: TestClient) -> None:
    inicio = http.get("/")
    assert inicio.status_code == 200
    assert "QA de historias" in inicio.text
    assert http.get("/app.js").status_code == 200
    assert http.get("/estilos.css").status_code == 200
