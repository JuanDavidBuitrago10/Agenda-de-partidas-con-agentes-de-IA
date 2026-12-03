"""Transcripción de MP4: unión de bloques y conversión a EventoVoz, sin modelos reales.

El transcriptor real (faster-whisper) se prueba en
``tests/integration/test_transcripcion_real.py``. Aquí un transcriptor guionado
devuelve segmentos fijos por archivo.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from qa_stories.domain.models import VoiceEvent
from qa_stories.preprocessing.audio import AudioBlock
from qa_stories.preprocessing.local_transcription import LocalTranscriber, to_segments
from qa_stories.preprocessing.timeline import UNKNOWN_SPEAKER
from qa_stories.preprocessing.transcription import (
    TranscribedSegment,
    Transcriber,
    Word,
    drop_degenerate,
    is_degenerate,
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


# --- Repetition loops (seen on a real meeting) ---------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("No, no, no, no, no, no, no, no, no, no", True),
        ("que le pico a la gente, que le pico a la gente, que le pico a la gente", True),
        ("Sí.", False),
        ("Podemos lanzar el sincronismo y esperar y ver que la reserva ya no está", False),
    ],
)
def test_is_degenerate(text: str, expected: bool) -> None:
    assert is_degenerate(text) == expected


def test_drop_degenerate_removes_loops_and_long_runs_but_keeps_pairs() -> None:
    segments = [
        secs(0, 1, "Sí."),
        secs(1, 2, "Sí."),  # two in a row: normal
        secs(2, 3, "No, no, no, no, no, no, no, no"),
        secs(3, 4, "User Services Search App"),
        secs(4, 5, "User Services Search App"),
        secs(5, 6, "user services search app"),
        secs(6, 7, "Listo, probemos el endpoint."),
    ]

    kept = drop_degenerate(segments)

    assert [s.text for s in kept] == [
        "Sí.",
        "Sí.",
        "User Services Search App",
        "Listo, probemos el endpoint.",
    ]


# --- Whisper windows --------------------------------------------------------------------


class RecordingWhisper:
    """Stands in for WhisperModel: one phrase per window, 10 s in (past the overlap)."""

    def __init__(self) -> None:
        self.lengths: list[float] = []
        self.options: list[dict[str, object]] = []

    def transcribe(self, samples: Any, **options: object) -> tuple[list[Any], None]:
        self.lengths.append(len(samples) / 16_000)
        self.options.append(options)
        i = len(self.lengths)
        word = SimpleNamespace(start=10.0, end=11.0, word=f" ventana{i}")
        return [SimpleNamespace(start=10.0, end=11.0, text=f"ventana{i}", words=[word])], None


def test_local_transcriber_feeds_whisper_short_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from qa_stories.preprocessing import local_transcription

    monkeypatch.setattr(
        local_transcription, "read_samples", lambda path: np.zeros(100 * 16_000, np.float32)
    )
    transcriber = LocalTranscriber("small", "es", window_s=30)
    fake = RecordingWhisper()
    transcriber._whisper = fake  # type: ignore[assignment]

    segments = transcriber.transcribe(Path("audio.ogg"))

    # 100 s in 4 windows of 25 s (+5 s overlap), each starting fresh and deterministic.
    assert len(fake.lengths) == 4
    assert max(fake.lengths) <= 30.01
    assert all(
        o["temperature"] == 0.0 and o["condition_on_previous_text"] is False for o in fake.options
    )
    assert [round(s.start_s) for s in segments] == [10, 35, 60, 85]


# --- CUDA libraries (extra cuda) --------------------------------------------------------


def test_load_cuda_libraries_returns_false_without_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qa_stories.preprocessing import local_transcription

    monkeypatch.setattr(local_transcription, "_package_dir", lambda package: None)

    assert local_transcription.load_cuda_libraries() is False


def test_load_cuda_libraries_loads_cublas_before_cudnn_globally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from qa_stories.preprocessing import local_transcription

    for package, name in local_transcription.CUDA_LIBRARIES:
        lib = tmp_path / package / "lib"
        lib.mkdir(parents=True, exist_ok=True)
        (lib / name).touch()
    loaded: list[tuple[str, int]] = []
    monkeypatch.setattr(local_transcription.sys, "platform", "linux")
    monkeypatch.setattr(local_transcription, "_package_dir", lambda package: tmp_path / package)
    monkeypatch.setattr(
        local_transcription.ctypes, "CDLL", lambda path, mode: loaded.append((path, mode))
    )

    assert local_transcription.load_cuda_libraries() is True
    assert [Path(p).name for p, _ in loaded] == [
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcudnn.so.9",
    ]
    assert all(mode == local_transcription.ctypes.RTLD_GLOBAL for _, mode in loaded)


def test_load_cuda_libraries_preloads_windows_dlls_by_full_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Registering the folder alone is not enough on Windows: CTranslate2 opens
    # cublas64_12.dll by name and only finds it if it is already loaded.
    from qa_stories.preprocessing import local_transcription

    for package, name in local_transcription.CUDA_LIBRARIES_WINDOWS:
        bin_dir = tmp_path / package / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / name).touch()
    loaded: list[str] = []
    registered: list[str] = []
    monkeypatch.setattr(local_transcription.sys, "platform", "win32")
    monkeypatch.setattr(local_transcription, "_package_dir", lambda package: tmp_path / package)
    monkeypatch.setattr(local_transcription.ctypes, "CDLL", lambda path, mode: loaded.append(path))
    monkeypatch.setattr(
        local_transcription.os, "add_dll_directory", registered.append, raising=False
    )

    assert local_transcription.load_cuda_libraries() is True
    assert [Path(p).name for p in loaded] == [
        "cublasLt64_12.dll",
        "cublas64_12.dll",
        "cudnn64_9.dll",
    ]
    assert all(Path(p).is_absolute() for p in loaded)
    assert sorted(Path(d).parent.name for d in registered) == ["nvidia.cublas", "nvidia.cudnn"]


def test_load_cuda_libraries_returns_false_when_a_windows_dll_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from qa_stories.preprocessing import local_transcription

    (tmp_path / "nvidia.cublas" / "bin").mkdir(parents=True)
    (tmp_path / "nvidia.cublas" / "bin" / "cublas64_12.dll").touch()
    monkeypatch.setattr(local_transcription.sys, "platform", "win32")
    monkeypatch.setattr(local_transcription, "_package_dir", lambda package: tmp_path / package)

    assert local_transcription.load_cuda_libraries() is False


def test_cpu_transcriber_does_not_load_cuda_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    from qa_stories.preprocessing import local_transcription

    def fail() -> bool:
        raise AssertionError("no debe cargar CUDA en CPU")

    monkeypatch.setattr(local_transcription, "load_cuda_libraries", fail)
    monkeypatch.setattr("faster_whisper.WhisperModel", lambda *a, **k: object())

    LocalTranscriber("small", "es", device="cpu")._load()
