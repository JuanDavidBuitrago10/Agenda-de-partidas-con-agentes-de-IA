"""RF-08: validación de la salida del estructurador."""

import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from tests.unit.salida_referencia import salida_referencia

from qa_historias.dominio.modelos import EventoVoz, LineaDeTiempo
from qa_historias.dominio.validacion import (
    SalidaInvalida,
    id_mencionado,
    validar_salida,
)
from qa_historias.ingesta.base import leer_carpeta_reunion
from qa_historias.preprocesamiento.linea_tiempo import construir_linea_de_tiempo


@pytest.fixture
def linea(dir_sim_2611: Path) -> LineaDeTiempo:
    reunion = leer_carpeta_reunion(dir_sim_2611)
    assert reunion.frames is not None
    return construir_linea_de_tiempo("sim-2611", reunion, reunion.frames, ZoneInfo("UTC"))


def validar(salida: dict[str, Any], linea: LineaDeTiempo) -> Any:
    return validar_salida(json.dumps(salida, ensure_ascii=False), linea)


def con_historia(indice: int, **cambios: Any) -> dict[str, Any]:
    salida = salida_referencia()
    salida["historias"][indice].update(cambios)
    return salida


# --- Caso feliz ------------------------------------------------------------------------


def test_salida_de_referencia_es_valida(linea: LineaDeTiempo) -> None:
    resultado = validar(salida_referencia(), linea)
    assert resultado.rechazados == []
    assert [v.registro.historia_id for v in resultado.validos] == ["HU-18", "HU-20", "HU-21"]
    assert len(resultado.sin_asignar) == 1
    assert resultado.en_revision == []


# --- Regla 1: contrato ------------------------------------------------------------------


@pytest.mark.parametrize("historia_id", ["HU18", "US-18", "hu-18"])
def test_rechaza_id_mal_formado(linea: LineaDeTiempo, historia_id: str) -> None:
    resultado = validar(con_historia(0, historia_id=historia_id), linea)
    assert [r.historia_id for r in resultado.rechazados] == [historia_id]
    assert len(resultado.validos) == 2  # las otras historias siguen entrando


def test_rechaza_campos_fuera_del_contrato(linea: LineaDeTiempo) -> None:
    resultado = validar(con_historia(1, prioridad="alta"), linea)
    assert resultado.rechazados[0].historia_id == "HU-20"
    assert any("prioridad" in m for m in resultado.rechazados[0].motivos)


def test_rechaza_elemento_que_no_es_objeto(linea: LineaDeTiempo) -> None:
    salida = salida_referencia()
    salida["historias"].append("HU-22")
    resultado = validar(salida, linea)
    assert resultado.rechazados[0].historia_id is None


# --- Regla 2: ID dicho o visible ---------------------------------------------------------


def test_rechaza_id_que_no_aparece(linea: LineaDeTiempo) -> None:
    resultado = validar(con_historia(2, historia_id="HU-99"), linea)
    assert "HU-99 no se dice ni se ve" in resultado.rechazados[0].motivos[0]


def test_id_visible_en_pantalla(linea: LineaDeTiempo) -> None:
    assert id_mencionado("HU-20", linea)  # "la veinte" en palabras, pero visible


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("Empecemos por la HU-7", True),
        ("revisemos la hu 7 ahora", True),
        ("Hoy vemos la 7 y la 8", True),
        ("pruebo con 49.999, 50.000 y 50.001 filas", False),  # HU-50 no se menciona
        ("son 150 filas", False),
        ("la 7.", True),
    ],
)
def test_id_dicho_en_voz(texto: str, esperado: bool) -> None:
    numero = "50" if "filas" in texto else "7"
    linea = LineaDeTiempo(
        reunion_id="x",
        fecha="2026-11-26",  # type: ignore[arg-type]
        eventos=[EventoVoz(t="00:00:01", hablante="Laura", texto=texto)],
    )
    assert id_mencionado(f"HU-{numero}", linea) is esperado


# --- Reglas 3 y 4: minutos y capturas existen -------------------------------------------


def test_rechaza_minuto_que_no_es_de_ningun_evento(linea: LineaDeTiempo) -> None:
    salida = salida_referencia()
    salida["historias"][0]["casos_de_prueba"][0]["minuto"] = "00:02:41"
    resultado = validar(salida, linea)
    assert "00:02:41" in resultado.rechazados[0].motivos[0]


def test_rechaza_captura_inexistente(linea: LineaDeTiempo) -> None:
    resultado = validar(con_historia(0, capturas_clave=["frames/sim-2611/9999.png"]), linea)
    assert "9999.png" in resultado.rechazados[0].motivos[0]


def test_reporta_todos_los_motivos_juntos(linea: LineaDeTiempo) -> None:
    resultado = validar(
        con_historia(0, historia_id="HU-99", capturas_clave=["no-existe.png"]), linea
    )
    assert len(resultado.rechazados[0].motivos) == 2


# --- Regla 5: tramos coherentes ------------------------------------------------------------


def test_rechaza_segmento_invertido(linea: LineaDeTiempo) -> None:
    resultado = validar(
        con_historia(1, segmentos=[{"inicio": "00:09:05", "fin": "00:04:30"}]), linea
    )
    assert "termina antes de empezar" in resultado.rechazados[0].motivos[0]


def test_rechaza_tramo_sin_asignar_invertido(linea: LineaDeTiempo) -> None:
    salida = salida_referencia()
    salida["sin_asignar"][0].update(inicio="00:16:20", fin="00:15:20")
    resultado = validar(salida, linea)
    assert resultado.sin_asignar == []
    assert resultado.rechazados[0].seccion == "sin_asignar"


def test_rechaza_tramo_sin_asignar_mal_formado(linea: LineaDeTiempo) -> None:
    salida = salida_referencia()
    salida["sin_asignar"].append({"inicio": "15:20", "fin": "00:16:20", "motivo": "x"})
    resultado = validar(salida, linea)
    assert len(resultado.sin_asignar) == 1
    assert resultado.rechazados[0].seccion == "sin_asignar"


# --- Regla 6: sin duplicados -------------------------------------------------------------


def test_rechaza_historia_duplicada(linea: LineaDeTiempo) -> None:
    salida = salida_referencia()
    salida["historias"].append(salida_referencia()["historias"][0])
    resultado = validar(salida, linea)
    assert len(resultado.validos) == 3
    assert "repetida" in resultado.rechazados[0].motivos[0]


# --- Regla 7: revisión -------------------------------------------------------------------


@pytest.mark.parametrize(("confianza", "revision"), [(0.69, True), (0.7, False), (0.95, False)])
def test_confianza_baja_marca_para_revision(
    linea: LineaDeTiempo, confianza: float, revision: bool
) -> None:
    resultado = validar(con_historia(0, confianza_id=confianza), linea)
    assert resultado.rechazados == []
    assert resultado.validos[0].revision is revision
    assert (resultado.en_revision == ["HU-18"]) is revision


# --- Forma general -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "texto",
    [
        "no es json",
        "[]",
        '{"historias": []}',
        '{"historias": [], "sin_asignar": [], "extra": 1}',
        '{"historias": {}, "sin_asignar": []}',
    ],
)
def test_forma_general_invalida(linea: LineaDeTiempo, texto: str) -> None:
    with pytest.raises(SalidaInvalida):
        validar_salida(texto, linea)
