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

from pydantic import BaseModel, Field

# "hh:mm:ss". Horas de dos dígitos; minutos y segundos entre 00 y 59.
PATRON_TIEMPO = r"^\d{2}:[0-5]\d:[0-5]\d$"
Tiempo = Annotated[str, Field(pattern=PATRON_TIEMPO)]

PATRON_HISTORIA_ID = r"^HU-\d+$"


# --- Línea de tiempo (salida del preprocesamiento, entrada del agente) --------


class EventoVoz(BaseModel):
    t: Tiempo
    tipo: Literal["voz"] = "voz"
    hablante: str
    texto: str


class EventoPantalla(BaseModel):
    t: Tiempo
    tipo: Literal["pantalla"] = "pantalla"
    frame: str  # ruta relativa del PNG
    descripcion: str
    ids_visibles: list[str] = []


Evento = Annotated[EventoVoz | EventoPantalla, Field(discriminator="tipo")]


class LineaDeTiempo(BaseModel):
    reunion_id: str
    fecha: date
    eventos: list[Evento]


# --- Salida del agente estructurador -----------------------------------------


class Segmento(BaseModel):
    inicio: Tiempo
    fin: Tiempo


class CasoDePrueba(BaseModel):
    descripcion: str
    minuto: Tiempo


class RegistroDeHistoria(BaseModel):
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


class TramoSinAsignar(BaseModel):
    inicio: Tiempo
    fin: Tiempo
    motivo: str


class SalidaEstructurador(BaseModel):
    historias: list[RegistroDeHistoria]
    sin_asignar: list[TramoSinAsignar]
