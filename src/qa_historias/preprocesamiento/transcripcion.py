"""Transcripción del audio de un MP4 a eventos de voz (alternativa al transcript de Meet).

La especificación (sección 10, riesgos) prevé transcribir el audio del MP4 con
Whisper "como alternativa detrás de la misma interfaz". Este módulo es esa
interfaz y la lógica que no depende del motor:

- ``Transcriptor`` transcribe **un** archivo de audio y devuelve segmentos con
  tiempos relativos a ese archivo. Hoy hay una implementación local
  (``transcripcion_local.py``); una remota (API) se agrega sin tocar nada más.
- ``unir_bloques`` pasa los segmentos de cada bloque a tiempos del video
  completo y resuelve el solape entre bloques.
- ``transcribir_bloques`` hace las dos cosas y devuelve ``EventoVoz``, el mismo
  contrato que sale del transcript de Meet. El resto del pipeline no distingue
  de dónde vino la voz.

Cómo se resuelve el solape
--------------------------
Dos bloques vecinos comparten unos segundos de audio, así que lo dicho ahí sale
dos veces, y el borde de cada bloque suele traer una frase cortada. Se fija un
**punto de corte en la mitad del solape**: del bloque anterior se toma lo que
empieza antes del corte y del siguiente, lo que empieza después. Así cada
palabra se toma del bloque donde tiene más contexto a ambos lados (la mitad
del solape como mínimo), que es donde Whisper la transcribe mejor.

Si un segmento cruza el corte y trae tiempos por palabra, se parte por palabras
(nada se pierde ni se repite). Si no los trae, se decide por su inicio.
"""

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from qa_historias.dominio.modelos import EventoVoz, segundos_a_tiempo
from qa_historias.preprocesamiento.audio import BloqueAudio
from qa_historias.preprocesamiento.linea_tiempo import HABLANTE_DESCONOCIDO

log = logging.getLogger(__name__)


class Palabra(BaseModel):
    model_config = ConfigDict(frozen=True)

    inicio_s: float = Field(ge=0)
    fin_s: float = Field(ge=0)
    texto: str


class SegmentoTranscrito(BaseModel):
    """Una frase transcrita. Los tiempos son relativos al archivo transcrito
    hasta que ``unir_bloques`` los pasa a tiempos del video."""

    model_config = ConfigDict(frozen=True)

    inicio_s: float = Field(ge=0)
    fin_s: float = Field(ge=0)
    texto: str
    palabras: list[Palabra] = []


class Transcriptor(ABC):
    """Transcribe un archivo de audio. No escribe nada (salvo su propia caché de modelo)."""

    @property
    @abstractmethod
    def modelo(self) -> str:
        """Nombre del modelo usado, para los logs."""

    @abstractmethod
    def transcribir(self, audio: Path) -> list[SegmentoTranscrito]:
        """Segmentos de ``audio`` en orden, con tiempos relativos a ese archivo."""


# --- Unión de bloques (lógica pura) ------------------------------------------------------


def _desplazar(segmento: SegmentoTranscrito, desplazamiento: float) -> SegmentoTranscrito:
    return SegmentoTranscrito(
        inicio_s=segmento.inicio_s + desplazamiento,
        fin_s=segmento.fin_s + desplazamiento,
        texto=segmento.texto,
        palabras=[
            Palabra(
                inicio_s=p.inicio_s + desplazamiento,
                fin_s=p.fin_s + desplazamiento,
                texto=p.texto,
            )
            for p in segmento.palabras
        ],
    )


def _de_palabras(palabras: list[Palabra]) -> SegmentoTranscrito:
    # Whisper entrega cada palabra con su espacio inicial (" hola"): unir sin
    # separador y quitar los bordes conserva la puntuación tal como vino.
    return SegmentoTranscrito(
        inicio_s=palabras[0].inicio_s,
        fin_s=palabras[-1].fin_s,
        texto="".join(p.texto for p in palabras).strip(),
        palabras=palabras,
    )


def _recortar(
    segmentos: list[SegmentoTranscrito], desde: float | None, hasta: float | None
) -> list[SegmentoTranscrito]:
    """Lo que empieza en ``[desde, hasta)``. Un segmento que cruza un límite se
    parte por palabras si las trae; si no, cuenta su inicio."""

    def dentro(t: float) -> bool:
        return (desde is None or t >= desde) and (hasta is None or t < hasta)

    resultado = []
    for segmento in segmentos:
        if segmento.palabras:
            palabras = [p for p in segmento.palabras if dentro(p.inicio_s)]
            if palabras:
                resultado.append(
                    segmento if len(palabras) == len(segmento.palabras) else _de_palabras(palabras)
                )
        elif dentro(segmento.inicio_s):
            resultado.append(segmento)
    return resultado


def unir_bloques(
    transcritos: list[tuple[BloqueAudio, list[SegmentoTranscrito]]],
) -> list[SegmentoTranscrito]:
    """Pasa los segmentos de cada bloque a tiempos del video y resuelve el solape.

    ``transcritos`` viene en el orden de los bloques. El punto de corte entre un
    bloque y el siguiente es la mitad de la zona que comparten.
    """
    cortes = [
        (actual.fin_s + siguiente.inicio_s) / 2
        for (actual, _), (siguiente, _) in zip(transcritos, transcritos[1:], strict=False)
    ]
    unidos: list[SegmentoTranscrito] = []
    for i, (bloque, segmentos) in enumerate(transcritos):
        absolutos = [_desplazar(s, bloque.inicio_s) for s in segmentos]
        desde = cortes[i - 1] if i > 0 else None
        hasta = cortes[i] if i < len(cortes) else None
        unidos.extend(_recortar(absolutos, desde, hasta))
    return unidos


def a_eventos_voz(segmentos: list[SegmentoTranscrito]) -> list[EventoVoz]:
    """``EventoVoz`` por segmento con texto. Whisper no identifica a quien habla.

    El segundo se trunca (09:05.9 → 09:05), con la misma regla que el
    transcript de Meet en ``linea_tiempo.py``.
    """
    return [
        EventoVoz(
            t=segundos_a_tiempo(int(s.inicio_s)),
            hablante=HABLANTE_DESCONOCIDO,
            texto=s.texto.strip(),
        )
        for s in sorted(segmentos, key=lambda s: s.inicio_s)
        if s.texto.strip()
    ]


def transcribir_bloques(bloques: list[BloqueAudio], transcriptor: Transcriptor) -> list[EventoVoz]:
    """Transcribe cada bloque y devuelve la voz de todo el video, en orden."""
    transcritos = []
    for i, bloque in enumerate(bloques, start=1):
        inicio = time.monotonic()
        segmentos = transcriptor.transcribir(bloque.ruta)
        log.info(
            "bloque transcrito",
            extra={
                "bloque": f"{i}/{len(bloques)}",
                "modelo": transcriptor.modelo,
                "segmentos": len(segmentos),
                "audio_s": round(bloque.duracion_s, 1),
                "tardo_s": round(time.monotonic() - inicio, 1),
            },
        )
        transcritos.append((bloque, segmentos))
    return a_eventos_voz(unir_bloques(transcritos))
