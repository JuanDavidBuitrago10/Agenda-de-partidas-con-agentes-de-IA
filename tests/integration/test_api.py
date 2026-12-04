"""RF-11 y RF-12: API HTTP y web, contra Postgres (base de pruebas) con modelo falso."""

import json
import re
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from tests.conftest import RAIZ
from tests.unit.fake_clients import ScriptedModel, pedir
from tests.unit.fake_embeddings import FakeEmbeddings

from qa_stories.api import Services, create_app
from qa_stories.config import Settings
from qa_stories.persistence.db import connect

pytestmark = pytest.mark.db


def crear_cliente_http(
    url_pruebas: str, data_dir: Path, model: ScriptedModel | None = None
) -> TestClient:
    config = Settings(
        data_dir=data_dir,
        web_dir=RAIZ / "web",
        qa_model="modelo-de-prueba",  # type: ignore[call-arg]
        # Sin reintentos: el modelo guionado no repite respuestas (los reintentos
        # tienen su propia prueba unitaria).
        max_llm_retries=0,  # type: ignore[call-arg]
    )
    services = Services(
        config,
        connection_factory=lambda: connect(url_pruebas),
        model_factory=lambda: model or ScriptedModel(),
        embeddings_factory=FakeEmbeddings,
    )
    return TestClient(create_app(services))


@pytest.fixture
def http(url_pruebas: str, base_con_sim_2611: Path) -> TestClient:
    return crear_cliente_http(url_pruebas, base_con_sim_2611)


def eventos_sse(text: str) -> list[tuple[str, Any]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


# --- Historias y reuniones ---------------------------------------------------------------------


def test_listar_historias(http: TestClient) -> None:
    reply = http.get("/stories")
    assert reply.status_code == 200
    assert [h["id"] for h in reply.json()] == ["HU-18", "HU-20", "HU-21"]


def test_detalle_de_historia(http: TestClient) -> None:
    detail = http.get("/stories/HU-18").json()
    assert detail["title"] == "Recuperar contraseña"
    [record] = detail["records"]
    assert record["meeting_id"] == "sim-2611"
    assert len(record["record"]["segments"]) == 2
    assert {c["frame"] for c in detail["screenshots"]} == {
        "frames/sim-2611/0105.png",
        "frames/sim-2611/0220.png",
    }


def test_historia_inexistente(http: TestClient) -> None:
    assert http.get("/stories/HU-404").status_code == 404


def test_listar_reuniones(http: TestClient) -> None:
    [meeting] = http.get("/meetings").json()
    assert meeting["id"] == "sim-2611"
    assert meeting["stories"] == ["HU-18", "HU-20", "HU-21"]
    assert meeting["participants"] == ["Andrés", "Camila", "Laura"]
    assert meeting["has_video"] is False


def test_video_inexistente(http: TestClient) -> None:
    assert http.get("/meetings/sim-2611/video").status_code == 404


def test_video_existente(
    url_pruebas: str, connection: psycopg.Connection[tuple[Any, ...]], base_con_sim_2611: Path
) -> None:
    (base_con_sim_2611 / "meetings" / "sim-2611" / "video.mp4").write_bytes(b"mp4 falso")
    with connection.transaction():
        connection.execute(
            "UPDATE meetings SET video_path = 'meetings/sim-2611/video.mp4' WHERE id = 'sim-2611'"
        )
    http = crear_cliente_http(url_pruebas, base_con_sim_2611)
    reply = http.get("/meetings/sim-2611/video")
    assert reply.status_code == 200
    assert reply.headers["content-type"] == "video/mp4"


def test_video_no_sale_de_la_carpeta_de_datos(
    url_pruebas: str, connection: psycopg.Connection[tuple[Any, ...]], base_con_sim_2611: Path
) -> None:
    with connection.transaction():
        connection.execute(
            "UPDATE meetings SET video_path = '../../pyproject.toml' WHERE id = 'sim-2611'"
        )
    http = crear_cliente_http(url_pruebas, base_con_sim_2611)
    assert http.get("/meetings/sim-2611/video").status_code == 404


# --- Chat ------------------------------------------------------------------------------------


def test_chat_en_streaming_y_conversacion_guardada(
    url_pruebas: str, base_con_sim_2611: Path
) -> None:
    model = ScriptedModel(
        [pedir("get_story", {"story_id": "HU-21"})],
        "Hasta 50.000 filas (reunión sim-2611, min 13:05).",
    )
    http = crear_cliente_http(url_pruebas, base_con_sim_2611, model)

    reply = http.post("/chat", json={"message": "¿Límite de filas?"})
    assert reply.status_code == 200
    assert reply.headers["content-type"].startswith("text/event-stream")
    events = eventos_sse(reply.text)
    tipos = [e[0] for e in events]
    assert tipos[0] == "conversation"
    assert "tool" in tipos
    assert tipos.count("text") > 1  # llegó en trozos
    assert tipos[-1] == "end"
    end = events[-1][1]
    assert end["text"] == "Hasta 50.000 filas (reunión sim-2611, min 13:05)."
    assert end["tools"][0]["name"] == "get_story"

    # La conversación quedó guardada, con las herramientas junto a la respuesta.
    conversation_id = events[0][1]["id"]
    saved = http.get(f"/conversations/{conversation_id}").json()
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert saved["messages"][1]["tools"][0]["arguments"] == {"story_id": "HU-21"}
    assert saved["messages"][1]["tools"][0]["results"] == 1


def test_chat_continua_una_conversacion(url_pruebas: str, base_con_sim_2611: Path) -> None:
    model = ScriptedModel("Primera.", "Segunda.")
    http = crear_cliente_http(url_pruebas, base_con_sim_2611, model)
    primera = eventos_sse(http.post("/chat", json={"message": "uno"}).text)
    conversation_id = primera[0][1]["id"]

    http.post("/chat", json={"message": "dos", "conversation_id": conversation_id})

    # El segundo turno le llegó al modelo con el historial.
    contenidos = [m.content for m in model.llamadas[1][1:]]
    assert contenidos == ["uno", "Primera.", "dos"]
    saved = http.get(f"/conversations/{conversation_id}").json()
    assert [m["text"] for m in saved["messages"]] == ["uno", "Primera.", "dos", "Segunda."]


def test_lista_de_conversaciones_para_retomarlas(
    url_pruebas: str, connection: psycopg.Connection[tuple[Any, ...]], base_con_sim_2611: Path
) -> None:
    from qa_stories.persistence import repositories

    vacia = repositories.create_conversation(connection)  # sin mensajes: no se lista
    http = crear_cliente_http(
        url_pruebas, base_con_sim_2611, ScriptedModel("Uno.", "Dos.", "Tres.")
    )
    primera = eventos_sse(http.post("/chat", json={"message": "¿Primera pregunta?"}).text)
    segunda = eventos_sse(http.post("/chat", json={"message": "¿Segunda pregunta?"}).text)
    # Retomar la primera la vuelve la más reciente.
    http.post("/chat", json={"message": "¿Y algo más?", "conversation_id": primera[0][1]["id"]})

    items = http.get("/conversations").json()
    assert [c["id"] for c in items] == [primera[0][1]["id"], segunda[0][1]["id"]]
    assert str(vacia) not in {c["id"] for c in items}
    assert items[0]["title"] == "¿Primera pregunta?"  # el título es la primera pregunta
    assert (items[0]["messages"], items[1]["messages"]) == (4, 2)
    assert items[0]["updated_at"] >= items[1]["updated_at"]
    assert http.get("/conversations", params={"limit": 1}).json()[0]["id"] == items[0]["id"]
    assert http.get("/conversations", params={"limit": 0}).status_code == 422


def test_chat_con_conversacion_inexistente(http: TestClient) -> None:
    reply = http.post(
        "/chat",
        json={"message": "hola", "conversation_id": "00000000-0000-0000-0000-000000000000"},
    )
    assert reply.status_code == 404


def test_chat_valida_la_entrada(http: TestClient) -> None:
    assert http.post("/chat", json={"message": ""}).status_code == 422


def test_chat_error_del_modelo_viaja_como_evento(url_pruebas: str, base_con_sim_2611: Path) -> None:
    import httpx
    import openai

    caido = openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    http = crear_cliente_http(url_pruebas, base_con_sim_2611, ScriptedModel(caido))
    events = eventos_sse(http.post("/chat", json={"message": "hola"}).text)
    assert events[-1][0] == "error"
    assert events[-1][1]["message"].startswith("Falló la llamada al modelo del agente de QA")
    saved = http.get(f"/conversations/{events[0][1]['id']}").json()
    assert saved["messages"][1]["text"].startswith("[Error]")


def test_conversacion_inexistente(http: TestClient) -> None:
    assert http.get("/conversations/00000000-0000-0000-0000-000000000000").status_code == 404


# --- OpenAPI y web --------------------------------------------------------------------------


def test_delete_a_conversation(
    url_pruebas: str, connection: psycopg.Connection[tuple[Any, ...]], base_con_sim_2611: Path
) -> None:
    http = crear_cliente_http(url_pruebas, base_con_sim_2611, ScriptedModel("Uno.", "Dos."))
    kept = eventos_sse(http.post("/chat", json={"message": "se queda"}).text)[0][1]["id"]
    gone = eventos_sse(http.post("/chat", json={"message": "se borra"}).text)[0][1]["id"]

    assert http.delete(f"/conversations/{gone}").status_code == 204

    assert http.get(f"/conversations/{gone}").status_code == 404
    assert [c["id"] for c in http.get("/conversations").json()] == [kept]
    assert http.delete(f"/conversations/{gone}").status_code == 404  # already gone
    assert http.delete("/conversations/no-es-un-uuid").status_code == 422
    # Checked from another connection: the delete was committed.
    with psycopg.connect(url_pruebas) as other:
        count = other.execute("SELECT count(*) FROM qa_conversations").fetchone()
    assert count is not None and count[0] == 1


def test_documentacion_openapi(http: TestClient) -> None:
    assert http.get("/docs").status_code == 200
    rutas = http.get("/openapi.json").json()["paths"]
    for path in [
        "/stories",
        "/stories/{story_id}",
        "/meetings",
        "/conversations",
        "/chat",
        "/conversations/{conversation_id}",
    ]:
        assert path in rutas


def test_sirve_la_web(http: TestClient) -> None:
    start = http.get("/")
    assert start.status_code == 200
    assert "QA de historias" in start.text
    # The build of frontend/ (Vite) names its files with a hash: they are read from the page.
    assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', start.text)
    assert any(a.endswith(".js") for a in assets)
    assert any(a.endswith(".css") for a in assets)
    for asset in assets:
        assert http.get(asset).status_code == 200
