"""The web's files are revalidated on every load, so an update shows without a forced reload."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from qa_stories.api.app import RevalidatedStaticFiles


def test_web_files_ask_the_browser_to_revalidate(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<p>hola</p>")
    (tmp_path / "app.js").write_text("console.log(1)")
    app = FastAPI()
    app.mount("/", RevalidatedStaticFiles(directory=tmp_path, html=True), name="web")
    client = TestClient(app)

    for path in ("/", "/app.js"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"

    # Unchanged file: the browser's copy is reused (304, no body).
    etag = client.get("/app.js").headers["etag"]
    assert client.get("/app.js", headers={"If-None-Match": etag}).status_code == 304
