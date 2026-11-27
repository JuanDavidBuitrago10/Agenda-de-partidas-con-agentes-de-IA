"""Contratos de datos del dominio (sección 6 de la especificación).

Estos modelos son la frontera entre capas: ningún módulo pasa diccionarios
sueltos. También son la frontera entre agentes y código: el agente
estructurador devuelve JSON y el código lo convierte en ``SalidaEstructurador``.
Si no valida, no entra al sistema.

Dos detalles de implementación respecto al texto de la sección 6, sin cambiar
la forma de los datos:

1. ``Tiempo`` se declara como ``Annotated[str, Field(pattern=...)]``. Es un
   ``str`` igual que en la especificación, pero Pydantic valida el formato
   ``hh:mm:ss`` en cada campo que lo usa.
2. ``LineaDeTiempo.eventos`` usa una unión discriminada por ``tipo``. El JSON
   es idéntico; la diferencia es que Pydantic elige el modelo según ``tipo`` y
   da errores claros en lugar de probar los dos modelos a ciegas.

Las reglas que necesitan contexto (un minuto citado existe en la línea de
tiempo, una captura existe, etc.) no van aquí sino en ``validacion.py``
(RF-08, fase 3). Aquí solo va lo que se puede validar mirando un objeto solo.
"""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# "hh:mm:ss". Horas de dos dígitos; minutos y segundos entre 00 y 59.
PATRON_TIEMPO = r"^\d{2}:[0-5]\d:[0-5]\d$"
Tiempo = Annotated[str, Field(pattern=PATRON_TIEMPO)]

PATRON_HISTORIA_ID = r"^HU-\d+$"


def segundos_a_tiempo(segundos: int) -> str:
    """``545`` → ``"00:09:05"``."""
    if segundos < 0:
        raise ValueError(f"Un tiempo no puede ser negativo: {segundos}")
    horas, resto = divmod(segundos, 3600)
    if horas > 99:
        raise ValueError(f"Un tiempo no puede superar 99 horas: {segundos} s")
    minutos, seg = divmod(resto, 60)
    return f"{horas:02d}:{minutos:02d}:{seg:02d}"


def tiempo_a_segundos(t: str) -> int:
    """``"00:09:05"`` → ``545``. Útil para ordenar y comparar tiempos."""
    horas, minutos, segundos = (int(parte) for parte in t.split(":"))
    return horas * 3600 + minutos * 60 + segundos


class Contrato(BaseModel):
    """Base de todos los contratos del dominio.

    ``extra="forbid"``: un campo que no está en el contrato es un error, no se
    ignora. Si el agente inventa un campo (por ejemplo ``prioridad``), la
    validación lo rechaza en vez de descartarlo en silencio. Es la misma idea
    de RF-08: lo inválido se reporta, no se corrige callando.
    """

    model_config = ConfigDict(extra="forbid")


# --- Línea de tiempo (salida del preprocesamiento, entrada del agente) --------


class EventoVoz(Contrato):
    t: Tiempo
    tipo: Literal["voz"] = "voz"
    hablante: str
    texto: str


class EventoPantalla(Contrato):
    t: Tiempo
    tipo: Literal["pantalla"] = "pantalla"
    frame: str  # ruta relativa del PNG
    descripcion: str
    ids_visibles: list[str] = []


Evento = Annotated[EventoVoz | EventoPantalla, Field(discriminator="tipo")]


class LineaDeTiempo(Contrato):
    reunion_id: str
    fecha: date
    eventos: list[Evento]


# --- Salida del agente estructurador -----------------------------------------


class Segmento(Contrato):
    inicio: Tiempo
    fin: Tiempo


class CasoDePrueba(Contrato):
    descripcion: str
    minuto: Tiempo


class RegistroDeHistoria(Contrato):
    historia_id: str = Field(pattern=PATRON_HISTORIA_ID)
    titulo: str
    # Una historia puede tener varios segmentos no contiguos (RF-07).
    segmentos: list[Segmento] = Field(min_length=1)
    resumen: str
    comportamiento_esperado: list[str]
    casos_de_prueba: list[CasoDePrueba]
    casos_borde: list[str]
    preguntas_abiertas: list[str]
    capturas_clave: list[str]
    confianza_id: float = Field(ge=0, le=1)
    motivo_confianza: str


class TramoSinAsignar(Contrato):
    inicio: Tiempo
    fin: Tiempo
    motivo: str


class SalidaEstructurador(Contrato):
    historias: list[RegistroDeHistoria]
    sin_asignar: list[TramoSinAsignar]
