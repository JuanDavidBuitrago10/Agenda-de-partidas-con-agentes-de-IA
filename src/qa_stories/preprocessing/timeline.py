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
from qa_stories.ingestion.base import RawMeeting

UNKNOWN_SPEAKER = "Desconocido"


class InvalidTimeline(ValueError):
    """Los datos de entrada no permiten construir una línea de tiempo coherente."""


def offset(instant: datetime, recording_start: datetime) -> str:
    """Tiempo transcurrido desde el inicio de la grabación, en ``hh:mm:ss``."""
    seconds = int((instant - recording_start).total_seconds())
    if instant < recording_start:
        raise InvalidTimeline(
            f"El instante {instant.isoformat()} es anterior al inicio de la grabación "
            f"({recording_start.isoformat()})"
        )
    return seconds_to_time(seconds)


def _sort_key(event: VoiceEvent | ScreenEvent) -> tuple[int, int]:
    return (time_to_seconds(event.t), 0 if event.type == "screen" else 1)


def build_timeline(
    meeting_id: str,
    meeting: RawMeeting,
    screen_events: list[ScreenEvent],
    time_zone: ZoneInfo,
    voice_events: list[VoiceEvent] | None = None,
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
    recordings = meeting.recordings.recordings
    if len(recordings) != 1:
        raise InvalidTimeline(
            f"Se esperaba una grabación por reunión y hay {len(recordings)}. "
            "¿La reunión pasó por dividir_por_grabacion?"
        )
    start = recordings[0].start_time

    names = {p.name: p.visible_name for p in meeting.participants.participants}

    voices = (
        voice_events
        if voice_events is not None
        else [
            VoiceEvent(
                t=offset(entry.start_time, start),
                speaker=names.get(entry.participant, UNKNOWN_SPEAKER),
                text=entry.text,
            )
            for entry in meeting.transcript_entries.transcript_entries
        ]
    )
    events: list[VoiceEvent | ScreenEvent] = [*voices, *screen_events]
    events.sort(key=_sort_key)

    return Timeline(
        meeting_id=meeting_id,
        meeting_date=start.astimezone(time_zone).date(),
        meeting_title=meeting_title(meeting),
        events=events,
    )


def meeting_title(meeting: RawMeeting) -> str | None:
    """The recording's title when the source has one.

    web-videos keeps the uploaded file name in ``space`` ("web-videos/<name>");
    Meet's ``space`` is an opaque resource name, not a title.
    """
    space = meeting.record.space
    if not space.startswith("web-videos/"):
        return None
    name = space.removeprefix("web-videos/")
    return name.removesuffix(".mp4").removesuffix(".MP4").replace("_", " ").strip() or None
