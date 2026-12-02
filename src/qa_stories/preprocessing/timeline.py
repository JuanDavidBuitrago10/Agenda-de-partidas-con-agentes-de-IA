"""Línea de tiempo: une voz y pantalla en orden (RF-06).

Este módulo es la frontera entre el formato de Google y el dominio: recibe una
reunión en formato de la API (``ReunionCruda``) y devuelve una
``LineaDeTiempo``, que es lo único que verá el agente estructurador.

Es una función pura: no lee archivos, no escribe, no llama modelos. Por eso se
prueba sin fixtures de disco y es el lugar correcto para las reglas de tiempo:

- **Todos los tiempos se miden desde el inicio de la grabación**, no de la
  llamada, para que "minuto 09:05" sea el 09:05 del video.
- Los segundos se truncan (09:05.9 → 09:05): el enlace al minuto lleva a un
  punto donde la frase ya empezó o está por empezar, nunca después.
- Si voz y pantalla caen en el mismo segundo, va primero la pantalla: lo que se
  muestra da contexto a lo que se dice en ese momento.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

from qa_stories.domain.models import (
    ScreenEvent,
    Timeline,
    VoiceEvent,
    seconds_to_time,
    time_to_seconds,
)
from qa_stories.ingestion.base import ReunionCruda

UNKNOWN_SPEAKER = "Desconocido"


class LineaDeTiempoInvalida(ValueError):
    """Los datos de entrada no permiten construir una línea de tiempo coherente."""


def desplazamiento(instante: datetime, inicio_grabacion: datetime) -> str:
    """Tiempo transcurrido desde el inicio de la grabación, en ``hh:mm:ss``."""
    segundos = int((instante - inicio_grabacion).total_seconds())
    if instante < inicio_grabacion:
        raise LineaDeTiempoInvalida(
            f"El instante {instante.isoformat()} es anterior al inicio de la grabación "
            f"({inicio_grabacion.isoformat()})"
        )
    return seconds_to_time(segundos)


def _orden(evento: VoiceEvent | ScreenEvent) -> tuple[int, int]:
    return (time_to_seconds(evento.t), 0 if evento.type == "screen" else 1)


def construir_linea_de_tiempo(
    meeting_id: str,
    reunion: ReunionCruda,
    eventos_pantalla: list[ScreenEvent],
    zona_horaria: ZoneInfo,
    eventos_voz: list[VoiceEvent] | None = None,
) -> Timeline:
    """Arma la ``LineaDeTiempo`` de una reunión (una grabación).

    ``eventos_pantalla`` ya vienen con ``t`` relativo al video (así los produce
    el extractor de frames y así están en ``frames.json``). Las entradas del
    transcript traen hora absoluta y aquí se convierten.

    ``zona_horaria`` solo decide la ``fecha`` de la reunión: una grabación que
    empieza a las 20:00 en Bogotá ya es el día siguiente en UTC.

    ``eventos_voz``, si llega, reemplaza al transcript de Meet: es la voz ya
    transcrita del audio del video, con ``t`` relativo al video igual que la
    pantalla. Así esta función sigue siendo la única que arma la línea de
    tiempo, venga la voz de donde venga.
    """
    grabaciones = reunion.grabaciones.recordings
    if len(grabaciones) != 1:
        raise LineaDeTiempoInvalida(
            f"Se esperaba una grabación por reunión y hay {len(grabaciones)}. "
            "¿La reunión pasó por dividir_por_grabacion?"
        )
    start = grabaciones[0].start_time

    nombres = {p.name: p.nombre_visible for p in reunion.participantes.participants}

    voces = (
        eventos_voz
        if eventos_voz is not None
        else [
            VoiceEvent(
                t=desplazamiento(entrada.start_time, start),
                speaker=nombres.get(entrada.participant, UNKNOWN_SPEAKER),
                text=entrada.text,
            )
            for entrada in reunion.entradas_transcript.transcript_entries
        ]
    )
    events: list[VoiceEvent | ScreenEvent] = [*voces, *eventos_pantalla]
    events.sort(key=_orden)

    return Timeline(
        meeting_id=meeting_id,
        meeting_date=start.astimezone(zona_horaria).date(),
        events=events,
    )
