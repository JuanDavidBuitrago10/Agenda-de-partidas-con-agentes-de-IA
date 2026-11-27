"""Fixtures de pytest compartidas por todas las pruebas."""

from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
DIR_SIM_2611 = RAIZ / "fixtures" / "reuniones" / "sim-2611"


@pytest.fixture
def dir_sim_2611() -> Path:
    """Carpeta con la reunión de ejemplo del apéndice A."""
    return DIR_SIM_2611
