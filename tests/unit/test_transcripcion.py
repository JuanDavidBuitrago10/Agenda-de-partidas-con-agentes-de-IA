"""Transcripción de MP4: unión de bloques y conversión a EventoVoz, sin modelos reales.

El transcriptor real (faster-whisper) se prueba en
``tests/integracion/test_transcripcion_real.py``. Aquí un transcriptor guionado
devuelve segmentos fijos por archivo.
"""

from pathlib import Path
from types import SimpleNamespace

from qa_historias.dominio.modelos import EventoVoz
from qa_historias.preprocesamiento.audio import BloqueAudio
from qa_historias.preprocesamiento.linea_tiempo import HABLANTE_DESCONOCIDO
from qa_historias.preprocesamiento.transcripcion import (
    Palabra,
    SegmentoTranscrito,
    Transcriptor,
    a_eventos_voz,
    transcribir_bloques,
    unir_bloques,
)
from qa_historias.preprocesamiento.transcripcion_local import TranscriptorLocal, a_segmentos


def seg(inicio: float, fin: float, texto: str, palabras: bool = False) -> SegmentoTranscrito:
    """Segmento; con ``palabras=True`` reparte el tiempo por igual entre sus palabras."""
    lista: list[Palabra] = []
    if palabras:
        trozos = texto.split()
        paso = (fin - inicio) / len(trozos)
        lista = [
            Palabra(inicio_s=inicio + i * paso, fin_s=inicio + (i + 1) * paso, texto=f" {t}")
            for i, t in enumerate(trozos)
        ]
    return SegmentoTranscrito(inicio_s=inicio, fin_s=fin, texto=texto, palabras=lista)


def bloque(nombre: str, inicio: float, fin: float) -> BloqueAudio:
    return BloqueAudio(ruta=Path(nombre), inicio_s=inicio, fin_s=fin)


def textos(segmentos: list[SegmentoTranscrito]) -> list[str]:
    return [s.texto for s in segmentos]


class TranscriptorGuionado(Transcriptor):
    def __init__(self, guion: dict[str, list[SegmentoTranscrito]]) -> None:
        self.guion = guion
        self.pedidos: list[Path] = []

    @property
    def modelo(self) -> str:
        return "guionado"

    def transcribir(self, audio: Path) -> list[SegmentoTranscrito]:
        self.pedidos.append(audio)
        return self.guion[audio.name]


# --- unir_bloques ----------------------------------------------------------------------


def test_un_solo_bloque_conserva_segmentos_y_tiempos() -> None:
    segmentos = [seg(0, 2, "hola"), seg(5, 8, "chao")]

    assert unir_bloques([(bloque("a", 0, 10), segmentos)]) == segmentos


def test_los_tiempos_de_cada_bloque_se_desplazan_al_video() -> None:
    # Bloques de 100 s con 10 s de solape: [0, 110) y [100, 200). Corte en 105.
    unidos = unir_bloques(
        [
            (bloque("a", 0, 110), [seg(30, 32, "uno")]),
            (bloque("b", 100, 200), [seg(40, 43, "dos")]),
        ]
    )

    assert [(s.inicio_s, s.texto) for s in unidos] == [(30, "uno"), (140, "dos")]


def test_lo_dicho_en_el_solape_no_se_repite() -> None:
    # "en el solape" ocurre en 101-104 del video: sale en los dos bloques.
    unidos = unir_bloques(
        [
            (bloque("a", 0, 110), [seg(90, 95, "antes"), seg(101, 104, "en el solape")]),
            (bloque("b", 100, 200), [seg(1, 4, "en el solape"), seg(20, 22, "despues")]),
        ]
    )

    assert textos(unidos) == ["antes", "en el solape", "despues"]


def test_la_frase_cortada_al_inicio_del_bloque_siguiente_se_descarta() -> None:
    # La frase empieza en 98 (bloque a la tiene entera); el bloque b solo oye el final.
    unidos = unir_bloques(
        [
            (bloque("a", 0, 110), [seg(98, 103, "una frase completa")]),
            (bloque("b", 100, 200), [seg(0, 3, "frase completa"), seg(30, 31, "otra")]),
        ]
    )

    assert textos(unidos) == ["una frase completa", "otra"]


def test_un_segmento_que_cruza_el_corte_se_parte_por_palabras() -> None:
    # Corte en 105. En el bloque a la frase va de 102 a 108 (seis palabras de 1 s).
    # El bloque a aporta las que empiezan antes de 105; el b, las que empiezan después.
    unidos = unir_bloques(
        [
            (bloque("a", 0, 110), [seg(102, 108, "uno dos tres cuatro cinco seis", palabras=True)]),
            (bloque("b", 100, 200), [seg(2, 8, "uno dos tres CUATRO CINCO SEIS", palabras=True)]),
        ]
    )

    assert textos(unidos) == ["uno dos tres", "CUATRO CINCO SEIS"]
    assert [s.inicio_s for s in unidos] == [102, 105]


def test_sin_tiempos_por_palabra_decide_el_inicio_del_segmento() -> None:
    unidos = unir_bloques(
        [
            (bloque("a", 0, 110), [seg(103, 108, "empieza antes del corte")]),
            (bloque("b", 100, 200), [seg(3, 8, "empieza antes del corte")]),
        ]
    )

    assert textos(unidos) == ["empieza antes del corte"]


def test_tres_bloques_cada_corte_en_la_mitad_de_su_solape() -> None:
    unidos = unir_bloques(
        [
            (bloque("a", 0, 110), [seg(104, 104.5, "a-antes"), seg(106, 107, "a-despues")]),
            (
                bloque("b", 100, 210),
                [seg(5.5, 6, "b-uno"), seg(104, 104.5, "b-antes"), seg(106, 107, "b-despues")],
            ),
            (bloque("c", 200, 300), [seg(4, 5, "c-antes"), seg(6, 7, "c-despues")]),
        ]
    )

    # Cortes en 105 y 205.
    assert textos(unidos) == ["a-antes", "b-uno", "b-antes", "c-despues"]


def test_sin_bloques_no_hay_segmentos() -> None:
    assert unir_bloques([]) == []


# --- a_eventos_voz / transcribir_bloques ---------------------------------------------


def test_eventos_de_voz_con_tiempo_truncado_y_hablante_desconocido() -> None:
    eventos = a_eventos_voz([seg(545.9, 550, " Buenos días ")])

    assert eventos == [EventoVoz(t="00:09:05", hablante=HABLANTE_DESCONOCIDO, texto="Buenos días")]


def test_segmentos_vacios_se_descartan_y_el_resto_queda_en_orden() -> None:
    eventos = a_eventos_voz([seg(20, 21, "segundo"), seg(5, 6, "  "), seg(10, 11, "primero")])

    assert [e.texto for e in eventos] == ["primero", "segundo"]


def test_transcribir_bloques_transcribe_cada_bloque_una_vez_y_une() -> None:
    transcriptor = TranscriptorGuionado(
        {
            "b0.ogg": [seg(10, 12, "hola"), seg(101, 103, "repetida")],
            "b1.ogg": [seg(1, 3, "repetida"), seg(50, 52, "chao")],
        }
    )
    bloques = [bloque("b0.ogg", 0, 110), bloque("b1.ogg", 100, 200)]

    eventos = transcribir_bloques(bloques, transcriptor)

    assert transcriptor.pedidos == [Path("b0.ogg"), Path("b1.ogg")]
    assert [(e.t, e.texto) for e in eventos] == [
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

    segmentos = a_segmentos(crudos)

    assert segmentos[0].texto == "Hola equipo."
    assert [p.texto for p in segmentos[0].palabras] == [" Hola", " equipo."]
    assert segmentos[1].palabras == []


def test_a_segmentos_acota_tiempos_negativos_o_invertidos() -> None:
    crudos = [
        SimpleNamespace(
            start=-0.2,
            end=-0.1,
            text=" x",
            words=[SimpleNamespace(start=-0.3, end=-0.4, word=" x")],
        )
    ]

    (segmento,) = a_segmentos(crudos)

    assert (segmento.inicio_s, segmento.fin_s) == (0, 0)
    assert (segmento.palabras[0].inicio_s, segmento.palabras[0].fin_s) == (0, 0)


def test_transcriptor_local_no_carga_el_modelo_al_crearse() -> None:
    transcriptor = TranscriptorLocal("small", "es")

    assert transcriptor.modelo == "small"
    assert transcriptor._whisper is None
