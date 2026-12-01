import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from web_videos.app import crear_app
from web_videos.config import Configuracion

LLAVE = "llave-de-pruebas-con-mas-de-32-caracteres"
# Un MP4 mínimo: caja ftyp al inicio y relleno.
MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 1000


@pytest.fixture(autouse=True)
def entorno_limpio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Ninguna prueba lee el .env real ni variables VIDEOS_ del entorno."""
    for variable in list(os.environ):
        if variable.startswith("VIDEOS_"):
            monkeypatch.delenv(variable)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def config(tmp_path: Path) -> Configuracion:
    return Configuracion(
        _env_file=None,  # type: ignore[call-arg]
        api_key=SecretStr(LLAVE),
        dir_almacen=tmp_path / "almacen",
        max_mb=1,
    )


@pytest.fixture
def cliente(config: Configuracion) -> Iterator[TestClient]:
    with TestClient(crear_app(config), headers={"X-API-Key": LLAVE}) as cliente:
        yield cliente
