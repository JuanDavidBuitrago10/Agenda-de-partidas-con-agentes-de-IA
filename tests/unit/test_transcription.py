"""Transcripción de MP4: unión de bloques y conversión a EventoVoz, sin modelos reales.

El transcriptor real (faster-whisper) se prueba en
``tests/integration/test_transcripcion_real.py``. Aquí un transcriptor guionado
devuelve segmentos fijos por archivo.
"""

from pathlib import Path
from types import SimpleNamespace

from qa_stories.domain.models import VoiceEvent
from qa_stories.preprocessing.audio import AudioBlock
from qa_stories.preprocessing.local_transcription import LocalTranscriber, to_segments
from qa_stories.preprocessing.timeline import UNKNOWN_SPEAKER
from qa_stories.preprocessing.transcription import (
    TranscribedSegment,
    Transcriber,
    Word,
    merge_blocks,
    to_voice_events,
    transcribe_blocks,
)


def secs(start: float, end: float, text: str, words: bool = False) -> TranscribedSegment:
    """Segmento; con ``palabras=True`` reparte el tiempo por igual entre sus palabras."""
    items: list[Word] = []
    if words:
        trozos = text.split()
        paso = (end - start) / len(trozos)
        items = [
            Word(start_s=start + i * paso, end_s=start + (i + 1) * paso, text=f" {t}")
            for i, t in enumerate(trozos)
        ]
    return TranscribedSegment(start_s=start, end_s=end, text=text, words=items)


def block(name: str, start: float, end: float) -> AudioBlock:
    return AudioBlock(path=Path(name), start_s=start, end_s=end)


def textos(segments: list[TranscribedSegment]) -> list[str]:
    return [s.text for s in segments]


class TranscriptorGuionado(Transcriber):
    def __init__(self, script: dict[str, list[TranscribedSegment]]) -> None:
        self.script = script
        self.pedidos: list[Path] = []

    @property
    def model(self) -> str:
        return "guionado"

    def transcribe(self, audio: Path) -> list[TranscribedSegment]:
        self.pedidos.append(audio)
        return self.script[audio.name]


# --- unir_bloques ----------------------------------------------------------------------


def test_un_solo_bloque_conserva_segmentos_y_tiempos() -> None:
    segments = [secs(0, 2, "hola"), secs(5, 8, "chao")]

    assert merge_blocks([(block("a", 0, 10), segments)]) == segments


def test_los_tiempos_de_cada_bloque_se_desplazan_al_video() -> None:
    # Bloques de 100 s con 10 s de solape: [0, 110) y [100, 200). Corte en 105.
    merged = merge_blocks(
        [
            (block("a", 0, 110), [secs(30, 32, "uno")]),
            (block("b", 100, 200), [secs(40, 43, "dos")]),
        ]
    )

    assert [(s.start_s, s.text) for s in merged] == [(30, "uno"), (140, "dos")]


def test_lo_dicho_en_el_solape_no_se_repite() -> None:
    # "en el solape" ocurre en 101-104 del video: sale en los dos bloques.
    merged = merge_blocks(
        [
            (block("a", 0, 110), [secs(90, 95, "antes"), secs(101, 104, "en el solape")]),
            (block("b", 100, 200), [secs(1, 4, "en el solape"), secs(20, 22, "despues")]),
        ]
    )

    assert textos(merged) == ["antes", "en el solape", "despues"]


def test_la_frase_cortada_al_inicio_del_bloque_siguiente_se_descarta() -> None:
    # La frase empieza en 98 (bloque a la tiene entera); el bloque b solo oye el final.
    merged = merge_blocks(
        [
            (block("a", 0, 110), [secs(98, 103, "una frase completa")]),
            (block("b", 100, 200), [secs(0, 3, "frase completa"), secs(30, 31, "otra")]),
        ]
    )

    assert textos(merged) == ["una frase completa", "otra"]


def test_un_segmento_que_cruza_el_corte_se_parte_por_palabras() -> None:
    # Corte en 105. En el bloque a la frase va de 102 a 108 (seis palabras de 1 s).
    # El bloque a aporta las que empiezan antes de 105; el b, las que empiezan después.
    merged = merge_blocks(
        [
            (block("a", 0, 110), [secs(102, 108, "uno dos tres cuatro cinco seis", words=True)]),
            (block("b", 100, 200), [secs(2, 8, "uno dos tres CUATRO CINCO SEIS", words=True)]),
        ]
    )

    assert textos(merged) == ["uno dos tres", "CUATRO CINCO SEIS"]
    assert [s.start_s for s in merged] == [102, 105]


def test_sin_tiempos_por_palabra_decide_el_inicio_del_segmento() -> None:
    merged = merge_blocks(
        [
            (block("a", 0, 110), [secs(103, 108, "empieza antes del corte")]),
            (block("b", 100, 200), [secs(3, 8, "empieza antes del corte")]),
        ]
    )

    assert textos(merged) == ["empieza antes del corte"]


def test_tres_bloques_cada_corte_en_la_mitad_de_su_solape() -> None:
    merged = merge_blocks(
        [
            (block("a", 0, 110), [secs(104, 104.5, "a-antes"), secs(106, 107, "a-despues")]),
            (
                block("b", 100, 210),
                [secs(5.5, 6, "b-uno"), secs(104, 104.5, "b-antes"), secs(106, 107, "b-despues")],
            ),
            (block("c", 200, 300), [secs(4, 5, "c-antes"), secs(6, 7, "c-despues")]),
        ]
    )

    # Cortes en 105 y 205.
    assert textos(merged) == ["a-antes", "b-uno", "b-antes", "c-despues"]


def test_sin_bloques_no_hay_segmentos() -> None:
    assert merge_blocks([]) == []


# --- a_eventos_voz / transcribir_bloques ---------------------------------------------


def test_eventos_de_voz_con_tiempo_truncado_y_hablante_desconocido() -> None:
    events = to_voice_events([secs(545.9, 550, " Buenos días ")])

    assert events == [VoiceEvent(t="00:09:05", speaker=UNKNOWN_SPEAKER, text="Buenos días")]


def test_segmentos_vacios_se_descartan_y_el_resto_queda_en_orden() -> None:
    events = to_voice_events([secs(20, 21, "segundo"), secs(5, 6, "  "), secs(10, 11, "primero")])

    assert [e.text for e in events] == ["primero", "segundo"]


def test_transcribir_bloques_transcribe_cada_bloque_una_vez_y_une() -> None:
    transcriber = TranscriptorGuionado(
        {
            "b0.ogg": [secs(10, 12, "hola"), secs(101, 103, "repetida")],
            "b1.ogg": [secs(1, 3, "repetida"), secs(50, 52, "chao")],
        }
    )
    blocks = [block("b0.ogg", 0, 110), block("b1.ogg", 100, 200)]

    events = transcribe_blocks(blocks, transcriber)

    assert transcriber.pedidos == [Path("b0.ogg"), Path("b1.ogg")]
    assert [(e.t, e.text) for e in events] == [
        ("00:00:10", "hola"),
        ("00:01:41", "repetida"),
        ("00:02:30", "chao"),
    ]


# --- transcripcion_local sin cargar el modelo ----------------------------------------


def test_a_segmentos_convierte_la_salida_de_faster_whisper() -> None:
    crudos = [
        SimpleNamespace(
            start=1.0,
            end=2.5,
            text=" Hola equipo.",
            words=[
                SimpleNamespace(start=1.0, end=1.4, word=" Hola"),
                SimpleNamespace(start=1.5, end=2.5, word=" equipo."),
            ],
        ),
        SimpleNamespace(start=3.0, end=4.0, text=" Sin palabras", words=None),
    ]

    segments = to_segments(crudos)

    assert segments[0].text == "Hola equipo."
    assert [p.text for p in segments[0].words] == [" Hola", " equipo."]
    assert segments[1].words == []


def test_a_segmentos_acota_tiempos_negativos_o_invertidos() -> None:
    crudos = [
        SimpleNamespace(
            start=-0.2,
            end=-0.1,
            text=" x",
            words=[SimpleNamespace(start=-0.3, end=-0.4, word=" x")],
        )
    ]

    (segment,) = to_segments(crudos)

    assert (segment.start_s, segment.end_s) == (0, 0)
    assert (segment.words[0].start_s, segment.words[0].end_s) == (0, 0)


def test_transcriptor_local_no_carga_el_modelo_al_crearse() -> None:
    transcriber = LocalTranscriber("small", "es")

    assert transcriber.model == "small"
    assert transcriber._whisper is None
