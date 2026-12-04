"""Project settings with pydantic-settings (RNF-02, RNF-03).

Decisions:

- Everything is read from environment variables prefixed ``QA_`` (or from a
  local ``.env`` file, never versioned). The prefix avoids clashes with other
  tools' variables.
- Field names are English (team rule: code in English) but the variables keep
  their Spanish names, because people type them in their ``.env``: each field
  declares its variable as ``validation_alias``. ``populate_by_name`` lets the
  code and the tests pass fields by their Python name.
- RNF-03 forbids model names in the code. Model fields therefore have **no
  real default**: they are ``None`` and whoever uses them calls
  :meth:`Settings.require`, which fails with a clear message naming the missing
  variable. Suggested values live only in ``.env.example``.
- API keys are ``SecretStr``: they never show up in logs, ``repr`` or
  tracebacks. Only ``require`` reveals them, where they are used.
- LLM provider: OpenRouter (OpenAI-compatible API). Its URL is neither a
  secret nor a model name, so it has a default.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Data privacy (team decision, 2026-12-04): meetings carry screenshots, audio and
# client data. OpenRouter routes each call to one of several providers per model,
# and some keep or train on what they receive (free models above all). Every call
# asks OpenRouter to use only providers that neither store nor train on the data;
# if none can serve the model, the call fails instead of sending the data elsewhere.
PRIVATE_PROVIDER: dict[str, str] = {"data_collection": "deny"}
# OpenRouter marks free models with this suffix; they are rejected outright.
FREE_MODEL_SUFFIX = ":free"


def reject_free_model(model_id: str, variable: str) -> None:
    if model_id.strip().lower().endswith(FREE_MODEL_SUFFIX):
        raise ValueError(
            f"{variable} usa un modelo gratuito ({model_id}). No se permiten: sus "
            "proveedores pueden guardar o entrenar con los datos de las reuniones."
        )


# Values the person types (QA_MODO, qa ingest --modo): they stay in Spanish.
Mode = Literal["simulado", "real", "web-videos"]


class MissingSetting(RuntimeError):
    """An environment variable needed by the running step is missing."""


def _env(variable: str, default: Any = None, **constraints: Any) -> Any:
    """A field read from ``QA_<variable>``."""
    return Field(default=default, validation_alias=f"QA_{variable}", **constraints)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="QA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    @field_validator(
        "structurer_model",
        "vision_model",
        "qa_model",
        "embeddings_model",
        "transcription_model",
        "transcription_fallback_model",
    )
    @classmethod
    def _no_free_models(cls, value: str | None, info: Any) -> str | None:
        if value:
            field = cls.model_fields[info.field_name]
            reject_free_model(value, str(field.validation_alias))
        return value

    # --- Meeting source -----------------------------------------------------------
    # The mode only decides which MeetingSource implementation the pipeline gets.
    mode: Mode = _env("MODO", "simulado")

    # --- Logs (RNF-04) ---------------------------------------------------------------
    log_level: str = _env("NIVEL_LOG", "INFO")
    # Base path of the log files; each CLI command writes its own (qa-serve.log…).
    # Empty variable = stderr only. Under data/, so it never reaches git (RNF-08).
    log_file: Path | None = _env("ARCHIVO_LOG", Path("data/logs/qa.log"))
    # Rotated files kept per command (one per day with activity).
    log_days: int = _env("DIAS_LOG", 14, ge=1)

    # --- Time zone -----------------------------------------------------------------
    # Only decides each meeting's date (a recording at 20:00 in Bogotá is already
    # the next day in UTC). Minutes are always relative to the video.
    time_zone: str = _env("ZONA_HORARIA", "UTC")

    # --- Paths -----------------------------------------------------------------------
    fixtures_dir: Path = _env("DIR_FIXTURES", Path("fixtures/meetings"))
    data_dir: Path = _env("DIR_DATOS", Path("data"))

    # --- Database (phase 4) ----------------------------------------------------------
    # No default: the connection string includes credentials.
    database_url: str | None = _env("DATABASE_URL")

    # --- AI models (RNF-03) ----------------------------------------------------------
    structurer_model: str | None = _env("MODELO_ESTRUCTURADOR")
    vision_model: str | None = _env("MODELO_VISION")
    qa_model: str | None = _env("MODELO_QA")
    embeddings_model: str | None = _env("MODELO_EMBEDDINGS")

    # --- web-videos service (ingestion/web_videos.py) ---------------------------------
    # Meet recordings uploaded to the team's video service (QA_MODO=web-videos).
    # No defaults: the URL depends on who hosts it and the key is secret.
    web_videos_url: str | None = _env("WEB_VIDEOS_URL")
    web_videos_api_key: SecretStr | None = _env("WEB_VIDEOS_API_KEY")

    # --- OpenRouter (phase 3) --------------------------------------------------------
    openrouter_api_key: SecretStr | None = _env("OPENROUTER_API_KEY")
    openrouter_url: str = _env("OPENROUTER_URL", "https://openrouter.ai/api/v1")

    # --- Retries on transient provider failures -----------------------------------------
    # Timeouts, 429, 5xx: retried by the code with exponential backoff
    # (ModelRetryMiddleware / ToolRetryMiddleware). Not to be confused with agent rounds.
    max_llm_retries: int = _env("MAX_REINTENTOS_LLM", 2, ge=0)

    # --- Structurer --------------------------------------------------------------------
    # Temperature 0: same timeline, same output (as far as possible). The phase 3
    # criterion asks for 3 out of 3 runs.
    structurer_temperature: float = _env("TEMPERATURA_ESTRUCTURADOR", 0.0, ge=0, le=2)
    structurer_max_tokens: int = _env("MAX_TOKENS_ESTRUCTURADOR", 8000, gt=0)
    # Attempts to get valid JSON (RF-08): the first one + retries showing the error.
    structurer_max_attempts: int = _env("MAX_INTENTOS_ESTRUCTURADOR", 2, gt=0)

    # --- Remote embeddings (OpenRouter) ---------------------------------------------------
    # The dimension must match the vector(N) column of the current migration.
    embeddings_dims: int = _env("DIMS_EMBEDDINGS", 1024, gt=0)
    # Token cap per text. A longer text is rejected: never silently truncated.
    embeddings_max_tokens: int = _env("MAX_TOKENS_EMBEDDINGS", 8000, gt=0)

    # --- Audio to transcribe (preprocessing/audio.py) -------------------------------------
    # If the audio extracted from an MP4 exceeds either maximum, it is split into
    # equal-length blocks, each overlapping the next one by this many seconds.
    block_max_seconds: int = _env("MAX_SEGUNDOS_BLOQUE", 600, gt=0)
    block_max_mb: int = _env("MAX_MB_BLOQUE", 20, gt=0)
    # The merge cuts in the middle of the overlap: each word near the cut keeps at
    # least half the overlap of context on each side.
    block_overlap_seconds: int = _env("SOLAPE_SEGUNDOS_BLOQUE", 10, ge=0)

    # --- Audio transcription (preprocessing/transcription*.py) ------------------------------
    # Engine: "local" (faster-whisper, offline and free) or "api" (OpenRouter
    # speech-to-text, same key as the chat; see api_transcription.py).
    transcriber: Literal["local", "api"] = _env("TRANSCRIPTOR", "local")
    # No default (RNF-03). Local: small, medium, large-v3... API: an OpenRouter
    # slug such as assemblyai/universal-3-6-pro.
    transcription_model: str | None = _env("MODELO_TRANSCRIPCION")
    # API only: used for an audio block the main model could not transcribe.
    transcription_fallback_model: str | None = _env("MODELO_TRANSCRIPCION_RESPALDO")
    transcription_language: str = _env("IDIOMA_TRANSCRIPCION", "es")
    transcription_device: Literal["cpu", "cuda", "auto"] = _env("DISPOSITIVO_TRANSCRIPCION", "cpu")
    # Whisper is fed windows of this many seconds (see local_transcription.py).
    whisper_window_s: int = _env("VENTANA_WHISPER_SEGUNDOS", 30, gt=5)
    # Read who is speaking from the Meet speaker panel with local OCR (preprocessing/speakers.py).
    detect_speakers: bool = _env("DETECTAR_HABLANTES", True)
    # Read the shared screen (titles, story IDs) with local OCR (preprocessing/screen_ocr.py).
    read_screens: bool = _env("LEER_PANTALLA", True)
    # OCR recognition model (.onnx) and its character dictionary, shared by both readers.
    # No default (RNF-03); see OcrModel in preprocessing/speakers.py.
    ocr_model: str | None = _env("MODELO_OCR")
    ocr_dictionary: str | None = _env("DICCIONARIO_OCR")

    # --- QA agent (phase 5) ------------------------------------------------------------------
    qa_temperature: float = _env("TEMPERATURA_QA", 0.0, ge=0, le=2)
    qa_max_tokens: int = _env("MAX_TOKENS_QA", 6000, gt=0)
    # Cap on model → tools → model rounds, so a confused agent does not call tools
    # forever. The code decides it, not the model.
    qa_max_rounds: int = _env("MAX_RONDAS_QA", 6, gt=0)
    # An answer cut by QA_MAX_TOKENS_QA continues where it stopped, up to this many times.
    qa_max_continuations: int = _env("MAX_CONTINUACIONES_QA", 2, ge=0)

    # --- Orchestrator and specialists (phase 5) -----------------------------------------------
    # The QA agent orchestrates specialists that go back to the original screen or audio.
    # Catalog of models it may choose from, as JSON (see .env.example and
    # agents/model_catalog.py). No default (RNF-03): without it, no specialists.
    model_catalog: str | None = _env("CATALOGO_MODELOS")
    # What may leave the machine. Off by default: screenshots and audio clips go to the
    # model provider, and that needs the team's approval.
    allow_screenshots: bool = _env("PERMITIR_CAPTURAS", False)
    allow_audio: bool = _env("PERMITIR_AUDIO", False)
    # Caps per question, decided by the code (not the model).
    specialist_max_calls: int = _env("MAX_CONSULTAS_ESPECIALISTAS", 4, ge=0)
    specialist_max_usd: float = _env("MAX_USD_ESPECIALISTAS", 0.25, ge=0)
    specialist_max_tokens: int = _env("MAX_TOKENS_ESPECIALISTA", 3000, gt=0)

    # --- Screen reading with a vision model (phase 3) ---------------------------------------
    # With QA_PERMITIR_CAPTURAS=true and QA_MODELO_VISION set, each screen is also
    # described by a vision model (preprocessing/vision_describer.py); OCR stays as the
    # evidence for story IDs and as the fallback.
    vision_max_tokens: int = _env("MAX_TOKENS_VISION", 3000, gt=0)
    vision_workers: int = _env("HILOS_VISION", 4, gt=0)

    # --- API and web (phase 5) ------------------------------------------------------------
    host: str = _env("HOST", "127.0.0.1")
    port: int = _env("PUERTO", 8000)
    web_dir: Path = _env("DIR_WEB", Path("web"))

    @field_validator("log_file", mode="before")
    @classmethod
    def _empty_means_no_file(cls, value: Any) -> Any:
        # Without this, "QA_ARCHIVO_LOG=" parses as Path(".") and opening it fails.
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("time_zone")
    @classmethod
    def _zone_exists(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError(f"Zona horaria desconocida: {value!r}") from error
        return value

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.time_zone)

    @classmethod
    def variable_of(cls, field: str) -> str:
        """The environment variable of a field, e.g. ``qa_model`` → ``QA_MODELO_QA``."""
        alias = cls.model_fields[field].validation_alias
        return alias if isinstance(alias, str) else f"QA_{field.upper()}"

    def require(self, field: str) -> str:
        """Returns an optional field's value or fails explaining what is missing.

        It is called right where the value is needed, so a step that does not
        use models (for example, ingestion) does not demand configuring them.
        """
        value = getattr(self, field)
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if value is None or value == "":
            raise MissingSetting(
                f"Falta la variable de entorno {self.variable_of(field)}. Revisa .env.example."
            )
        return str(value)


@lru_cache
def get_settings() -> Settings:
    """One instance per process. Tests create ``Settings()`` directly."""
    return Settings()


class TracingSettings(BaseSettings):
    """LangSmith variables. They keep their own prefix (``LANGSMITH_``) because the
    LangSmith SDK reads them directly, not the project."""

    model_config = SettingsConfigDict(
        env_prefix="LANGSMITH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    tracing: str | None = None
    api_key: SecretStr | None = None
    endpoint: str | None = None
    project: str | None = None
    hide_inputs: str | None = None
    hide_outputs: str | None = None
    agent_id: str | None = None
    agent_environment: str | None = None


def enable_tracing() -> bool:
    """Copies ``LANGSMITH_*`` from ``.env`` into the process environment.

    pydantic-settings reads ``.env`` but exports nothing to ``os.environ``, and
    the LangSmith SDK only looks at ``os.environ``. What is already in the
    environment wins (so ``tests/conftest.py`` can turn tracing off). Returns
    whether tracing ends up enabled.
    """
    tracing = TracingSettings()
    for field in TracingSettings.model_fields:
        value = getattr(tracing, field)
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if value:
            os.environ.setdefault(f"LANGSMITH_{field.upper()}", str(value))
    return os.environ.get("LANGSMITH_TRACING", "").lower() == "true"
