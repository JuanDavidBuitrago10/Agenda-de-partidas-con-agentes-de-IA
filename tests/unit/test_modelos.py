"""Contratos de la sección 6: qué aceptan y qué rechazan."""

from datetime import date
from typing import Any

import pytest
from pydantic import ValidationError

from qa_historias.dominio.modelos import (
    CasoDePrueba,
    EventoPantalla,
    EventoVoz,
    LineaDeTiempo,
    RegistroDeHistoria,
    SalidaEstructurador,
    Segmento,
)


def registro_valido(**cambios: Any) -> dict[str, Any]:
    """Un RegistroDeHistoria mínimo y válido, para variar un campo por prueba."""
    base: dict[str, Any] = {
        "historia_id": "HU-18",
        "titulo": "Recuperar contraseña",
        "segmentos": [{"inicio": "00:00:42", "fin": "00:04:30"}],
        "resumen": "El usuario recibe un enlace por correo.",
        "comportamiento_esperado": ["El enlace vence a los 30 minutos"],
        "casos_de_prueba": [{"descripcion": "Enlace usado dos veces", "minuto": "00:02:40"}],
        "casos_borde": [],
        "preguntas_abiertas": [],
        "capturas_clave": ["frames/sim-2611/0105.png"],
        "confianza_id": 0.95,
        "motivo_confianza": "El ID se dice y se ve en pantalla.",
    }
    base.update(cambios)
    return base


# --- Tiempo -------------------------------------------------------------------


@pytest.mark.parametrize("t", ["00:00:00", "00:15:20", "01:59:59", "99:00:00"])
def test_tiempo_acepta_hh_mm_ss(t: str) -> None:
    assert Segmento(inicio=t, fin=t).inicio == t


@pytest.mark.parametrize(
    "t", ["15:20", "0:15:20", "00:60:00", "00:00:60", "00:15:20.5", "", "aa:bb:cc"]
)
def test_tiempo_rechaza_formatos_invalidos(t: str) -> None:
    with pytest.raises(ValidationError):
        CasoDePrueba(descripcion="x", minuto=t)


# --- Eventos y línea de tiempo --------------------------------------------------


def test_eventos_tienen_tipo_por_defecto() -> None:
    voz = EventoVoz(t="00:00:15", hablante="Laura", texto="Hola")
    pantalla = EventoPantalla(t="00:00:50", frame="frames/x.png", descripcion="Jira")
    assert voz.tipo == "voz"
    assert pantalla.tipo == "pantalla"
    assert pantalla.ids_visibles == []


def test_ids_visibles_no_se_comparte_entre_instancias() -> None:
    # Pydantic copia los valores por defecto mutables; lo verificamos porque
    # el contrato usa `= []`.
    a = EventoPantalla(t="00:00:50", frame="a.png", descripcion="a")
    a.ids_visibles.append("HU-1")
    b = EventoPantalla(t="00:00:51", frame="b.png", descripcion="b")
    assert b.ids_visibles == []


def test_linea_de_tiempo_elige_el_modelo_segun_tipo() -> None:
    linea = LineaDeTiempo.model_validate(
        {
            "reunion_id": "sim-2611",
            "fecha": "2026-11-26",
            "eventos": [
                {"t": "00:00:15", "tipo": "voz", "hablante": "Laura", "texto": "Hola"},
                {"t": "00:00:50", "tipo": "pantalla", "frame": "f.png", "descripcion": "Jira"},
            ],
        }
    )
    assert linea.fecha == date(2026, 11, 26)
    assert isinstance(linea.eventos[0], EventoVoz)
    assert isinstance(linea.eventos[1], EventoPantalla)


def test_linea_de_tiempo_rechaza_tipo_desconocido() -> None:
    with pytest.raises(ValidationError):
        LineaDeTiempo.model_validate(
            {
                "reunion_id": "sim-2611",
                "fecha": "2026-11-26",
                "eventos": [{"t": "00:00:15", "tipo": "chat", "texto": "Hola"}],
            }
        )


# --- RegistroDeHistoria ----------------------------------------------------------


def test_registro_valido() -> None:
    registro = RegistroDeHistoria.model_validate(registro_valido())
    assert registro.historia_id == "HU-18"


@pytest.mark.parametrize("historia_id", ["HU18", "hu-18", "HU-", "HU-18a", "US-18", " HU-18"])
def test_registro_rechaza_ids_mal_formados(historia_id: str) -> None:
    with pytest.raises(ValidationError):
        RegistroDeHistoria.model_validate(registro_valido(historia_id=historia_id))


def test_registro_exige_al_menos_un_segmento() -> None:
    with pytest.raises(ValidationError):
        RegistroDeHistoria.model_validate(registro_valido(segmentos=[]))


def test_registro_acepta_segmentos_no_contiguos() -> None:
    # RF-07: HU-18 vuelve en 09:05 sin cambiar la pantalla.
    segmentos = [
        {"inicio": "00:00:42", "fin": "00:04:30"},
        {"inicio": "00:09:05", "fin": "00:10:20"},
    ]
    registro = RegistroDeHistoria.model_validate(registro_valido(segmentos=segmentos))
    assert len(registro.segmentos) == 2


@pytest.mark.parametrize("confianza", [-0.01, 1.01])
def test_registro_rechaza_confianza_fuera_de_rango(confianza: float) -> None:
    with pytest.raises(ValidationError):
        RegistroDeHistoria.model_validate(registro_valido(confianza_id=confianza))


@pytest.mark.parametrize("confianza", [0, 0.69, 1])
def test_registro_acepta_confianza_en_rango(confianza: float) -> None:
    assert RegistroDeHistoria.model_validate(registro_valido(confianza_id=confianza))


def test_registro_rechaza_campos_faltantes() -> None:
    datos = registro_valido()
    del datos["motivo_confianza"]
    with pytest.raises(ValidationError):
        RegistroDeHistoria.model_validate(datos)


# --- SalidaEstructurador -----------------------------------------------------------


def test_salida_estructurador_ida_y_vuelta_json() -> None:
    salida = SalidaEstructurador.model_validate(
        {
            "historias": [registro_valido()],
            "sin_asignar": [
                {
                    "inicio": "00:15:20",
                    "fin": "00:16:20",
                    "motivo": "No se dijo a qué historia aplica.",
                }
            ],
        }
    )
    assert SalidaEstructurador.model_validate_json(salida.model_dump_json()) == salida


# --- Campos fuera del contrato -------------------------------------------------


def test_registro_rechaza_campos_que_no_estan_en_el_contrato() -> None:
    # Si el agente inventa un campo, se rechaza en lugar de ignorarse.
    with pytest.raises(ValidationError, match="prioridad"):
        RegistroDeHistoria.model_validate(registro_valido(prioridad="alta"))


def test_evento_rechaza_campos_que_no_estan_en_el_contrato() -> None:
    with pytest.raises(ValidationError):
        EventoVoz.model_validate(
            {"t": "00:00:15", "hablante": "Laura", "texto": "Hola", "emocion": "feliz"}
        )


def test_salida_rechaza_campos_extra_en_tramos_sin_asignar() -> None:
    with pytest.raises(ValidationError):
        SalidaEstructurador.model_validate(
            {
                "historias": [],
                "sin_asignar": [
                    {"inicio": "00:15:20", "fin": "00:16:20", "motivo": "x", "historia": "HU-21"}
                ],
            }
        )
