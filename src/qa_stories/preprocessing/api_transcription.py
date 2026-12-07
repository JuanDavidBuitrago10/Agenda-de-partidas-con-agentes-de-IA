"""Transcriber that calls a speech-to-text model through OpenRouter (RF-06).

Why an API: on a real meeting (2026-12-03, 18 windows of 30 s, validated by
listening) local Whisper ``small`` misheard domain words ("número de dinero"
for "número del itinerario", "Samarit" for "summary") and was unstable: the
same audio cut at another point gave another text. ``assemblyai/universal-3-6-pro``
and ``elevenlabs/scribe-v2`` got those stretches right for about USD 0.22-0.30
per meeting hour. Both models come from the ``.env`` (RNF-03), never the code.

Decisions:

- **A primary and a fallback model.** The fallback is used per audio block:
  if the primary still fails after the retries, only that block goes to the
  fallback, so a provider outage costs one block, not the meeting. The fallback
  is never used to "second-guess" a successful answer.
- **Whole blocks, no 30-s windows.** The windows exist because Whisper loops on
  long inputs; the hosted models took a 10-minute block in 3 s (AssemblyAI) and
  9 s (Scribe) with no loops.
- **Phrases are rebuilt from word timestamps.** The API returns one segment per
  block; a 10-minute "phrase" would be useless to cite. Words are grouped into
  phrases at sentence ends, pauses and a length cap. Word times also let
  ``merge_blocks`` cut the overlap between blocks without losing or repeating text.
- **Retries only for transient errors** (network, 408, 429, 5xx). Any other 4xx
  is a request the provider will keep rejecting, so it goes straight to the
  fallback model.
- The response is validated with Pydantic before use, like every model output.
"""

import base64
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx
from langsmith import traceable
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from qa_stories.config import PRIVATE_PROVIDER
from qa_stories.preprocessing.transcription import TranscribedSegment, Transcriber, Word

log = logging.getLogger(__name__)

# Multipart uploads above this size are rejected by OpenRouter; larger files
# go as base64 JSON (``input_audio``), which has no such cap.
MULTIPART_MAX_BYTES = 25 * 1024 * 1024
_TIMEOUT = httpx.Timeout(30.0, read=600.0)
_RETRYABLE = {408, 429}

# How words become phrases. A phrase is what the timeline cites with one minute.
# Measured on a 10-minute real block: a 1-s pause left 36 of 102 phrases with 3
# words or fewer (speakers pause mid-sentence); 2 s left 16 of 68, none over 19 s.
PAUSE_S = 2.0
MAX_WORDS = 40
_SENTENCE_END = re.compile(r"[.?!…]+[\"')\]»]*$")

_AUDIO_FORMATS = {".ogg": "ogg", ".wav": "wav", ".mp3": "mp3", ".flac": "flac", ".m4a": "m4a"}


class TranscriptionError(RuntimeError):
    """No configured model could transcribe an audio block."""


# --- Response contract --------------------------------------------------------------


class _Lenient(BaseModel):
    # Providers add their own fields (confidence, speaker...); only these are used.
    model_config = ConfigDict(extra="ignore")


class ApiWord(_Lenient):
    word: str
    start: float
    end: float


class ApiSegment(_Lenient):
    start: float
    end: float
    text: str


class ApiUsage(_Lenient):
    seconds: float | None = None
    cost: float | None = None


class ApiTranscription(_Lenient):
    text: str = ""
    words: list[ApiWord] = Field(default_factory=list)
    segments: list[ApiSegment] = Field(default_factory=list)
    usage: ApiUsage | None = None


# --- Words to phrases (pure logic) ---------------------------------------------------


def to_phrases(words: Sequence[ApiWord]) -> list[TranscribedSegment]:
    """Groups words into phrases: a new phrase starts after a sentence end, after
    a pause of ``PAUSE_S`` or more, or when the phrase reaches ``MAX_WORDS``."""
    phrases: list[list[Word]] = []
    current: list[Word] = []
    previous_end: float | None = None
    for item in words:
        text = item.word.strip()
        if not text:
            continue
        start = max(0.0, item.start)
        word = Word(start_s=start, end_s=max(start, item.end), text=f" {text}")
        if current and previous_end is not None and start - previous_end >= PAUSE_S:
            phrases.append(current)
            current = []
        current.append(word)
        previous_end = word.end_s
        if _SENTENCE_END.search(text) or len(current) >= MAX_WORDS:
            phrases.append(current)
            current = []
    if current:
        phrases.append(current)
    return [
        TranscribedSegment(
            start_s=p[0].start_s,
            end_s=p[-1].end_s,
            text="".join(w.text for w in p).strip(),
            words=p,
        )
        for p in phrases
    ]


def to_segments(response: ApiTranscription) -> list[TranscribedSegment]:
    """Phrases from word times; the provider's segments only if it sent no words."""
    if response.words:
        return to_phrases(response.words)
    return [
        TranscribedSegment(start_s=max(0.0, s.start), end_s=max(0.0, s.start, s.end), text=text)
        for s in response.segments
        if (text := s.text.strip())
    ]


# --- Transcriber ----------------------------------------------------------------------


class ApiTranscriber(Transcriber):
    def __init__(
        self,
        models: Sequence[str],
        language: str,
        base_url: str,
        api_key: Callable[[], str],
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not models:
            raise ValueError("Hace falta al menos un modelo de transcripción")
        self._models = list(dict.fromkeys(models))
        self._language = language
        self._max_retries = max_retries
        self._sleep = sleep
        self._base_url = base_url.rstrip("/")
        # The key is asked for on the first transcription, not when building: most
        # meetings bring a Meet transcript and never need it (RNF-03).
        self._api_key = api_key
        self._transport = transport
        self._http: httpx.Client | None = None
        # USD of each successful call, as the provider reports it (RNF-09).
        self.costs: list[float] = []

    @property
    def model(self) -> str:
        # The primary model names the transcription (and its cache): a block that
        # fell back is logged, but does not make the cache look stale.
        return self._models[0]

    def transcribe(self, audio: Path) -> list[TranscribedSegment]:
        errors = []
        for i, model in enumerate(self._models):
            try:
                segments = self._transcribe_with(model, audio)
            except TranscriptionError as error:
                errors.append(f"{model}: {error}")
                if i + 1 < len(self._models):
                    log.warning(
                        "el modelo de transcripción falló; se usa el de respaldo",
                        extra={
                            "model": model,
                            "fallback": self._models[i + 1],
                            "file": audio.name,
                        },
                    )
                continue
            if i > 0:
                log.info("bloque transcrito con el modelo de respaldo", extra={"model": model})
            return segments
        raise TranscriptionError(
            f"No se pudo transcribir {audio.name} con ningún modelo. " + " | ".join(errors)
        )

    # Not a LangChain call (plain HTTP), so it is traced by hand: one run per model
    # tried, which shows when a block fell back to the second model.
    @traceable(
        name="transcriber",
        run_type="chain",
        tags=["agent:transcriber"],
        process_inputs=lambda inputs: {"model": inputs["model"], "file": inputs["audio"].name},
    )
    def _transcribe_with(self, model: str, audio: Path) -> list[TranscribedSegment]:
        started = time.monotonic()
        response = self._post_with_retries(model, audio)
        try:
            parsed = ApiTranscription.model_validate_json(response.content)
        except ValidationError as error:
            raise TranscriptionError(f"respuesta con formato inesperado: {error}") from error
        segments = to_segments(parsed)
        if parsed.usage and parsed.usage.cost:
            self.costs.append(parsed.usage.cost)
        log.info(
            "audio transcrito por API",
            extra={
                "model": model,
                "file": audio.name,
                "segments": len(segments),
                "audio_s": parsed.usage.seconds if parsed.usage else None,
                "cost_usd": parsed.usage.cost if parsed.usage else None,
                "took_s": round(time.monotonic() - started, 1),
            },
        )
        return segments

    def _post_with_retries(self, model: str, audio: Path) -> httpx.Response:
        last = ""
        for attempt in range(self._max_retries + 1):
            if attempt:
                self._sleep(2.0**attempt)
            try:
                response = self._post(model, audio)
            except httpx.HTTPError as error:
                last = f"error de red: {error!r}"
                continue
            if response.status_code == 200:
                return response
            last = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code not in _RETRYABLE and response.status_code < 500:
                break
        raise TranscriptionError(last)

    @property
    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                base_url=self._base_url,
                headers={"Authorization": f"Bearer {self._api_key()}"},
                timeout=_TIMEOUT,
                transport=self._transport,
            )
        return self._http

    def _post(self, model: str, audio: Path) -> httpx.Response:
        fields: dict[str, str | list[str]] = {
            "model": model,
            "language": self._language,
            # verbose_json is what carries the word times.
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["word", "segment"],
            # Multipart carries it as JSON text; OpenRouter validates it (checked live).
            "provider": json.dumps(PRIVATE_PROVIDER),
        }
        audio_format = _AUDIO_FORMATS.get(audio.suffix.lower(), audio.suffix.lstrip("."))
        if audio.stat().st_size <= MULTIPART_MAX_BYTES:
            with audio.open("rb") as file:
                return self._client.post(
                    "/audio/transcriptions",
                    data=fields,
                    files={"file": (audio.name, file, f"audio/{audio_format}")},
                )
        payload = {
            "model": model,
            "language": self._language,
            "response_format": "verbose_json",
            "timestamp_granularities": ["word", "segment"],
            "provider": PRIVATE_PROVIDER,
            "input_audio": {
                "data": base64.b64encode(audio.read_bytes()).decode("ascii"),
                "format": audio_format,
            },
        }
        return self._client.post("/audio/transcriptions", json=payload)
