"""Validación de la salida del estructurador (RF-08).

El agente propone; este módulo decide qué entra al sistema. Reglas:

1. Cada registro cumple el contrato ``RegistroDeHistoria`` (tipos, formato
   ``HU-<número>``, sin campos extra).
2. El ID aparece **dicho o visible** en la reunión: en ``ids_visibles`` de
   alguna pantalla, o en la voz como ``HU-20`` o como el número suelto ("la 20").
   Un número escrito en palabras ("la veinte") no basta por sí solo.
3. Cada ``minuto`` de ``casos_de_prueba`` es el ``t`` exacto de un evento.
4. Cada ruta de ``capturas_clave`` es el ``frame`` de un evento de pantalla.
5. Cada segmento (y cada tramo sin asignar) tiene ``inicio <= fin``.
6. Un ``historia_id`` aparece una sola vez: varios tramos van como segmentos
   del mismo registro (RF-07). Un duplicado se rechaza.
7. ``confianza_id < 0.7`` no rechaza: marca el registro para revisión.

Un registro inválido **se rechaza y se reporta con sus motivos**; nunca se
corrige en silencio. Cada registro se valida por separado, así un error en una
historia no descarta las demás.

Este módulo es código puro del dominio: no lee archivos ni llama modelos.
"""

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from qa_historias.dominio.modelos import (
    EventoPantalla,
    EventoVoz,
    LineaDeTiempo,
    RegistroDeHistoria,
    TramoSinAsignar,
    tiempo_a_segundos,
)

UMBRAL_REVISION = 0.7  # RF-08


class SalidaInvalida(ValueError):
    """La salida no tiene la forma ``{"historias": [...], "sin_asignar": [...]}``."""


class RegistroValidado(BaseModel):
    registro: RegistroDeHistoria
    revision: bool  # True si confianza_id < UMBRAL_REVISION


class Rechazo(BaseModel):
    """Un elemento de la salida que no entra al sistema, y por qué."""

    seccion: str  # "historias" | "sin_asignar"
    indice: int
    historia_id: str | None
    motivos: list[str]


class ResultadoValidacion(BaseModel):
    validos: list[RegistroValidado]
    sin_asignar: list[TramoSinAsignar]
    rechazados: list[Rechazo]

    @property
    def en_revision(self) -> list[str]:
        return [v.registro.historia_id for v in self.validos if v.revision]


# --- Reglas individuales ---------------------------------------------------------------


def id_mencionado(historia_id: str, linea: LineaDeTiempo) -> bool:
    """Regla 2: ¿el ID se ve en pantalla o se dice en la reunión?"""
    numero = historia_id.removeprefix("HU-")
    # "HU-20", "HU 20", "hu-20"... o el número suelto. El número no puede ser parte
    # de otro número: "50" no cuenta dentro de "50.000" ni de "150".
    patron = re.compile(
        rf"(?:\bHU[-\s]?{numero}\b)|(?<![\w.,]){numero}(?![\w]|[.,]\d)", re.IGNORECASE
    )
    for evento in linea.eventos:
        if isinstance(evento, EventoPantalla) and historia_id in evento.ids_visibles:
            return True
        if isinstance(evento, EventoVoz) and patron.search(evento.texto):
            return True
    return False


def _motivos_de_reglas(registro: RegistroDeHistoria, linea: LineaDeTiempo) -> list[str]:
    tiempos = {e.t for e in linea.eventos}
    frames = {e.frame for e in linea.eventos if isinstance(e, EventoPantalla)}
    motivos: list[str] = []

    if not id_mencionado(registro.historia_id, linea):
        motivos.append(f"{registro.historia_id} no se dice ni se ve en la reunión")
    for caso in registro.casos_de_prueba:
        if caso.minuto not in tiempos:
            motivos.append(
                f"el caso de prueba {caso.descripcion!r} cita el minuto {caso.minuto}, "
                "que no es el de ningún evento"
            )
    for captura in registro.capturas_clave:
        if captura not in frames:
            motivos.append(f"la captura {captura!r} no existe en la línea de tiempo")
    for segmento in registro.segmentos:
        if tiempo_a_segundos(segmento.inicio) > tiempo_a_segundos(segmento.fin):
            motivos.append(f"el segmento {segmento.inicio}–{segmento.fin} termina antes de empezar")
    return motivos


def _errores_pydantic(error: ValidationError) -> list[str]:
    return [
        f"{'.'.join(str(p) for p in e['loc']) or 'registro'}: {e['msg']}" for e in error.errors()
    ]


# --- Validación completa ------------------------------------------------------------------


def _leer_raiz(json_texto: str) -> tuple[list[Any], list[Any]]:
    try:
        raiz = json.loads(json_texto)
    except json.JSONDecodeError as error:
        raise SalidaInvalida(f"La salida no es JSON: {error}") from error
    if not isinstance(raiz, dict):
        raise SalidaInvalida("La salida debe ser un objeto JSON")
    claves = set(raiz)
    if claves != {"historias", "sin_asignar"}:
        raise SalidaInvalida(
            f"La salida debe tener exactamente 'historias' y 'sin_asignar'; tiene {sorted(claves)}"
        )
    historias, sin_asignar = raiz["historias"], raiz["sin_asignar"]
    if not isinstance(historias, list) or not isinstance(sin_asignar, list):
        raise SalidaInvalida("'historias' y 'sin_asignar' deben ser listas")
    return historias, sin_asignar


def validar_salida(json_texto: str, linea: LineaDeTiempo) -> ResultadoValidacion:
    historias, tramos = _leer_raiz(json_texto)
    validos: list[RegistroValidado] = []
    rechazados: list[Rechazo] = []
    vistos: set[str] = set()

    for indice, elemento in enumerate(historias):
        historia_id = elemento.get("historia_id") if isinstance(elemento, dict) else None
        try:
            registro = RegistroDeHistoria.model_validate(elemento)
        except ValidationError as error:
            rechazados.append(
                Rechazo(
                    seccion="historias",
                    indice=indice,
                    historia_id=historia_id if isinstance(historia_id, str) else None,
                    motivos=_errores_pydantic(error),
                )
            )
            continue

        motivos = _motivos_de_reglas(registro, linea)
        if registro.historia_id in vistos:
            motivos.append(f"{registro.historia_id} está repetida; debe ser un solo registro")
        if motivos:
            rechazados.append(
                Rechazo(
                    seccion="historias",
                    indice=indice,
                    historia_id=registro.historia_id,
                    motivos=motivos,
                )
            )
            continue

        vistos.add(registro.historia_id)
        validos.append(
            RegistroValidado(registro=registro, revision=registro.confianza_id < UMBRAL_REVISION)
        )

    sin_asignar: list[TramoSinAsignar] = []
    for indice, elemento in enumerate(tramos):
        try:
            tramo = TramoSinAsignar.model_validate(elemento)
        except ValidationError as error:
            rechazados.append(
                Rechazo(
                    seccion="sin_asignar",
                    indice=indice,
                    historia_id=None,
                    motivos=_errores_pydantic(error),
                )
            )
            continue
        if tiempo_a_segundos(tramo.inicio) > tiempo_a_segundos(tramo.fin):
            rechazados.append(
                Rechazo(
                    seccion="sin_asignar",
                    indice=indice,
                    historia_id=None,
                    motivos=[f"el tramo {tramo.inicio}–{tramo.fin} termina antes de empezar"],
                )
            )
            continue
        sin_asignar.append(tramo)

    return ResultadoValidacion(validos=validos, sin_asignar=sin_asignar, rechazados=rechazados)
