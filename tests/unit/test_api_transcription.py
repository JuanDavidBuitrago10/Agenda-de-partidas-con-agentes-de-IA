"""RF-06: transcription through an OpenRouter speech-to-text model, without network.

A ``httpx.MockTransport`` stands in for OpenRouter; each test scripts its answers.
"""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from qa_stories import cli
from qa_stories.config import MissingSetting, Settings
from qa_stories.preprocessing import api_transcription
from qa_stories.preprocessing.api_transcription import (
    ApiTranscriber,
    ApiTranscription,
    ApiWord,
    TranscriptionError,
    to_phrases,
    to_segments,
)

Handler = Callable[[httpx.Request], httpx.Response]


def words(*items: tuple[str, float, float]) -> list[ApiWord]:
    return [ApiWord(word=w, start=s, end=e) for w, s, e in items]


def body(*items: tuple[str, float, float], cost: float = 0.05) -> dict[str, object]:
    return {
        "text": " ".join(w for w, _, _ in items),
        "segments": [{"start": 0, "end": 600, "text": "todo el bloque"}],
        "words": [{"word": w, "start": s, "end": e, "confidence": 0.9} for w, s, e in items],
        "usage": {"seconds": 600, "cost": cost},
    }


OK = body(("Hola", 0.0, 0.4), ("equipo.", 0.5, 1.0), ("Empecemos", 1.2, 1.8), ("ya.", 1.9, 2.1))


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    path = tmp_path / "bloque_000.ogg"
    path.write_bytes(b"OggS fake audio")
    return path


def transcriber(handler: Handler, models: tuple[str, ...] = ("main/model", "backup/model"),
                retries: int = 2) -> tuple[ApiTranscriber, list[float]]:  # fmt: skip
    waits: list[float] = []
    return (
        ApiTranscriber(
            list(models),
            "es",
            "https://router.test/api/v1/",
            lambda: "secret-key",
            max_retries=retries,
            transport=httpx.MockTransport(handler),
            sleep=waits.append,
        ),
        waits,
    )


def model_of(request: httpx.Request) -> str:
    """The ``model`` field of a multipart request."""
    content = request.read().decode("latin-1")
    return content.split('name="model"\r\n\r\n', 1)[1].split("\r\n", 1)[0]


# --- Words to phrases ------------------------------------------------------------------


def test_phrases_split_at_sentence_ends() -> None:
    phrases = to_phrases(
        words(("Hola", 0, 0.4), ("equipo.", 0.5, 1), ("¿Arrancamos?", 1.1, 1.8), ("Sí", 1.9, 2.0))
    )

    assert [p.text for p in phrases] == ["Hola equipo.", "¿Arrancamos?", "Sí"]
    assert [(p.start_s, p.end_s) for p in phrases] == [(0, 1), (1.1, 1.8), (1.9, 2.0)]


def test_phrases_split_at_long_pauses_even_without_punctuation() -> None:
    phrases = to_phrases(words(("entonces", 10, 10.5), ("vamos", 10.6, 11), ("listo", 13.5, 14)))

    assert [p.text for p in phrases] == ["entonces vamos", "listo"]


def test_phrases_are_capped_in_length() -> None:
    many = [(f"w{i}", i * 0.3, i * 0.3 + 0.2) for i in range(api_transcription.MAX_WORDS + 5)]

    phrases = to_phrases(words(*many))

    assert [len(p.words) for p in phrases] == [api_transcription.MAX_WORDS, 5]


def test_phrases_keep_word_times_for_merging_blocks() -> None:
    (phrase,) = to_phrases(words(("uno", 1.0, 1.2), ("dos.", 1.3, 1.6)))

    assert [(w.start_s, w.end_s, w.text) for w in phrase.words] == [
        (1.0, 1.2, " uno"),
        (1.3, 1.6, " dos."),
    ]


def test_phrases_skip_empty_words_and_clamp_bad_times() -> None:
    (phrase,) = to_phrases(words((" ", 0, 0.1), ("hola", -0.2, -0.3)))

    assert (phrase.text, phrase.start_s, phrase.end_s) == ("hola", 0, 0)


def test_segments_fall_back_to_provider_segments_without_words() -> None:
    segments = [{"start": 0, "end": 2, "text": " a b "}, {"start": 3, "end": 4, "text": " "}]
    response = ApiTranscription.model_validate({"text": "a b", "segments": segments})

    assert [(s.text, s.start_s) for s in to_segments(response)] == [("a b", 0)]


# --- Requests ------------------------------------------------------------------------


def test_sends_model_language_and_word_timestamps(audio: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=OK)

    api, _ = transcriber(handler)
    segments = api.transcribe(audio)

    (request,) = seen
    content = request.read().decode("latin-1")
    assert str(request.url) == "https://router.test/api/v1/audio/transcriptions"
    assert request.headers["Authorization"] == "Bearer secret-key"
    assert model_of(request) == "main/model"
    assert 'name="language"\r\n\r\nes' in content
    assert 'name="response_format"\r\n\r\nverbose_json' in content
    assert content.count('name="timestamp_granularities[]"') == 2
    assert 'filename="bloque_000.ogg"' in content
    assert 'name="provider"\r\n\r\n{"data_collection": "deny"}' in content
    assert [s.text for s in segments] == ["Hola equipo.", "Empecemos ya."]
    assert api.model == "main/model"


def test_large_files_go_as_base64_json(audio: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api_transcription, "MULTIPART_MAX_BYTES", 4)
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.read()))
        return httpx.Response(200, json=OK)

    api, _ = transcriber(handler)
    api.transcribe(audio)

    (payload,) = seen
    assert payload["model"] == "main/model"
    assert payload["timestamp_granularities"] == ["word", "segment"]
    assert payload["input_audio"] == {"data": "T2dnUyBmYWtlIGF1ZGlv", "format": "ogg"}
    assert payload["provider"] == {"data_collection": "deny"}


# --- Retries and fallback ---------------------------------------------------------------


def test_transient_errors_are_retried_on_the_same_model(audio: Path) -> None:
    answers = iter([httpx.Response(503), httpx.Response(429), httpx.Response(200, json=OK)])
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        models.append(model_of(request))
        return next(answers)

    api, waits = transcriber(handler)
    api.transcribe(audio)

    assert models == ["main/model"] * 3
    assert waits == [2.0, 4.0]


def test_network_errors_are_retried(audio: Path) -> None:
    calls = iter([httpx.ConnectError("caída"), httpx.Response(200, json=OK)])

    def handler(request: httpx.Request) -> httpx.Response:
        answer = next(calls)
        if isinstance(answer, Exception):
            raise answer
        return answer

    api, _ = transcriber(handler)
    assert api.transcribe(audio)


def test_fallback_model_takes_the_block_after_the_retries(
    audio: Path, caplog: pytest.LogCaptureFixture
) -> None:
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        models.append(model_of(request))
        if models[-1] == "main/model":
            return httpx.Response(502, text="provider down")
        return httpx.Response(200, json=OK)

    api, _ = transcriber(handler, retries=1)
    with caplog.at_level(logging.WARNING, logger="qa_stories"):
        segments = api.transcribe(audio)

    assert models == ["main/model", "main/model", "backup/model"]
    assert segments
    assert "respaldo" in caplog.text
    # The cache key stays the main model: one fallen-back block is not a new transcription.
    assert api.model == "main/model"


def test_client_errors_skip_retries_and_go_to_the_fallback(audio: Path) -> None:
    models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        models.append(model_of(request))
        if models[-1] == "main/model":
            return httpx.Response(400, json={"error": {"message": "unsupported"}})
        return httpx.Response(200, json=OK)

    api, waits = transcriber(handler)
    api.transcribe(audio)

    assert models == ["main/model", "backup/model"]
    assert waits == []


def test_fails_clearly_when_no_model_can_transcribe(audio: Path) -> None:
    api, _ = transcriber(lambda request: httpx.Response(500, text="boom"), retries=0)

    with pytest.raises(TranscriptionError, match="bloque_000.ogg con ningún modelo") as error:
        api.transcribe(audio)
    assert "main/model" in str(error.value) and "backup/model" in str(error.value)
    assert "secret-key" not in str(error.value)


def test_a_malformed_answer_counts_as_a_failure(audio: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if model_of(request) == "main/model":
            return httpx.Response(200, json={"words": [{"word": "x"}]})
        return httpx.Response(200, json=OK)

    api, _ = transcriber(handler)
    assert [s.text for s in api.transcribe(audio)] == ["Hola equipo.", "Empecemos ya."]


def test_needs_at_least_one_model() -> None:
    with pytest.raises(ValueError):
        ApiTranscriber([], "es", "https://router.test", lambda: "k")


# --- CLI wiring ------------------------------------------------------------------------


def test_cli_builds_the_api_transcriber_with_its_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QA_TRANSCRIPTOR", "api")
    monkeypatch.setenv("QA_MODELO_TRANSCRIPCION", "main/model")
    monkeypatch.setenv("QA_MODELO_TRANSCRIPCION_RESPALDO", "backup/model")
    monkeypatch.setenv("QA_OPENROUTER_API_KEY", "k")

    built = cli.create_transcriber(Settings(_env_file=None))  # type: ignore[call-arg]

    assert isinstance(built, ApiTranscriber)
    assert built._models == ["main/model", "backup/model"]


def test_cli_api_transcriber_asks_for_the_key_only_when_transcribing(
    monkeypatch: pytest.MonkeyPatch, audio: Path
) -> None:
    monkeypatch.setenv("QA_TRANSCRIPTOR", "api")
    monkeypatch.setenv("QA_MODELO_TRANSCRIPCION", "main/model")
    monkeypatch.delenv("QA_OPENROUTER_API_KEY", raising=False)

    # Building it must not fail: a meeting with a Meet transcript never transcribes.
    built = cli.create_transcriber(Settings(_env_file=None))  # type: ignore[call-arg]

    assert built is not None
    with pytest.raises(MissingSetting, match="QA_OPENROUTER_API_KEY"):
        built.transcribe(audio)
