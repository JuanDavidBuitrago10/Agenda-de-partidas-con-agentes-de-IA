"""Configuración del proyecto con pydantic-settings (RNF-02, RNF-03).

Decisiones:

- Todo se lee de variables de entorno con prefijo ``QA_`` (o de un archivo
  ``.env`` local, que nunca se versiona). El prefijo evita choques con
  variables de otras herramientas.
- RNF-03 prohíbe escribir nombres de modelos en el código. Por eso los campos
  de modelos **no tienen valor por defecto real**: valen ``None`` y quien los
  use llama a :meth:`Configuracion.requerir`, que falla con un mensaje claro si
  falta la variable. Los valores sugeridos viven solo en ``.env.example``.
- Las llaves de API son ``SecretStr``: no aparecen en logs, ``repr`` ni
  tracebacks. Solo ``requerir`` las revela, en el punto donde se usan.
- Proveedor de LLM: OpenRouter (API compatible con OpenAI). La URL no es un
  secreto ni un nombre de modelo, así que sí tiene valor por defecto.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Modo = Literal["simulado", "real", "web-videos"]


class ConfiguracionIncompleta(RuntimeError):
    """Falta una variable de entorno necesaria para el paso que se ejecuta."""


class Configuracion(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="QA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Fuente de la reunión -------------------------------------------------
    # El modo solo decide qué implementación de FuenteDeReunion usa el pipeline.
    modo: Modo = "simulado"

    # --- Logs (RNF-04) -------------------------------------------------------------
    nivel_log: str = "INFO"

    # --- Zona horaria ---------------------------------------------------------------
    # Solo decide la fecha de cada reunión (una grabación a las 20:00 en Bogotá ya
    # es el día siguiente en UTC). Los minutos siempre son relativos al video.
    zona_horaria: str = "UTC"

    # --- Rutas ----------------------------------------------------------------
    dir_fixtures: Path = Path("fixtures/reuniones")
    dir_datos: Path = Path("datos")

    # --- Base de datos (fase 4) -------------------------------------------------
    # Sin valor por defecto: la cadena incluye credenciales.
    database_url: str | None = None

    # --- Modelos de IA (RNF-03) ---------------------------------------------------
    modelo_estructurador: str | None = None
    modelo_vision: str | None = None
    modelo_qa: str | None = None
    modelo_embeddings: str | None = None

    # --- Servicio web-videos (ingesta/web_videos.py) -------------------------------
    # Grabaciones de Meet subidas al servicio de videos del equipo (QA_MODO=web-videos).
    # Sin valores por defecto: la URL cambia según quién lo aloje y la llave es secreta.
    web_videos_url: str | None = None
    web_videos_api_key: SecretStr | None = None

    # --- OpenRouter (fase 3) --------------------------------------------------------
    openrouter_api_key: SecretStr | None = None
    openrouter_url: str = "https://openrouter.ai/api/v1"

    # --- Reintentos ante fallos transitorios del proveedor ----------------------------
    # Timeouts, 429, 5xx: los reintenta el código con espera exponencial
    # (ModelRetryMiddleware / ToolRetryMiddleware). No confundir con las rondas del agente.
    max_reintentos_llm: int = Field(default=2, ge=0)

    # --- Estructurador --------------------------------------------------------------
    # Temperatura 0: misma línea de tiempo, misma salida (en lo posible). El
    # criterio de la fase 3 pide acertar 3 de 3 ejecuciones.
    temperatura_estructurador: float = Field(default=0.0, ge=0, le=2)
    max_tokens_estructurador: int = Field(default=8000, gt=0)
    # Intentos para obtener JSON válido (RF-08): el primero + los reintentos con el error.
    max_intentos_estructurador: int = Field(default=2, gt=0)

    # --- Embeddings remotos (OpenRouter) ------------------------------------------------
    # La dimensión debe coincidir con la columna vector(N) de la migración vigente.
    dims_embeddings: int = Field(default=1024, gt=0)
    # Tope de tokens por texto. Un texto más largo se rechaza: nunca se trunca en silencio.
    max_tokens_embeddings: int = Field(default=8000, gt=0)

    # --- Audio para transcribir (preprocesamiento/audio.py) ----------------------------
    # Si el audio extraído de un MP4 pasa de cualquiera de los dos máximos, se parte
    # en bloques de igual duración, cada uno con este solape sobre el siguiente.
    max_segundos_bloque: int = Field(default=600, gt=0)
    max_mb_bloque: int = Field(default=20, gt=0)
    # La unión corta en la mitad del solape: cada palabra cerca del corte conserva
    # al menos la mitad del solape de contexto a cada lado.
    solape_segundos_bloque: int = Field(default=10, ge=0)

    # --- Transcripción del audio (preprocesamiento/transcripcion*.py) ---------------
    # Motor: hoy solo "local" (faster-whisper). Una API remota se agregaría aquí.
    transcriptor: Literal["local"] = "local"
    # Sin valor por defecto (RNF-03): por ejemplo small, medium o large-v3.
    modelo_transcripcion: str | None = None
    idioma_transcripcion: str = "es"
    dispositivo_transcripcion: Literal["cpu", "cuda", "auto"] = "cpu"

    # --- Agente de QA (fase 5) --------------------------------------------------------
    temperatura_qa: float = Field(default=0.0, ge=0, le=2)
    max_tokens_qa: int = Field(default=2000, gt=0)
    # Tope de rondas modelo → herramientas → modelo, para que un agente confundido
    # no llame herramientas sin fin. Lo decide el código, no el modelo.
    max_rondas_qa: int = Field(default=6, gt=0)

    # --- API y web (fase 5) -------------------------------------------------------------
    host: str = "127.0.0.1"
    puerto: int = 8000
    dir_web: Path = Path("web")

    @field_validator("zona_horaria")
    @classmethod
    def _zona_existe(cls, valor: str) -> str:
        try:
            ZoneInfo(valor)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError(f"Zona horaria desconocida: {valor!r}") from error
        return valor

    @property
    def zona(self) -> ZoneInfo:
        return ZoneInfo(self.zona_horaria)

    def requerir(self, campo: str) -> str:
        """Devuelve el valor de un campo opcional o falla explicando qué falta.

        Se usa en el punto exacto donde el valor hace falta, así un paso que no
        usa modelos (por ejemplo, la ingesta) no exige configurarlos.
        """
        valor = getattr(self, campo)
        if isinstance(valor, SecretStr):
            valor = valor.get_secret_value()
        if valor is None or valor == "":
            variable = f"{self.model_config.get('env_prefix', '')}{campo}".upper()
            raise ConfiguracionIncompleta(
                f"Falta la variable de entorno {variable}. Revisa .env.example."
            )
        return str(valor)


@lru_cache
def obtener_configuracion() -> Configuracion:
    """Instancia única por proceso. En pruebas se crea ``Configuracion()`` directo."""
    return Configuracion()


class ConfiguracionTrazas(BaseSettings):
    """Variables de LangSmith. Llevan su prefijo propio (``LANGSMITH_``) porque las
    lee directamente el SDK de LangSmith, no el proyecto."""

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


def activar_trazas() -> bool:
    """Copia ``LANGSMITH_*`` del ``.env`` al entorno del proceso.

    pydantic-settings lee el ``.env`` pero no exporta nada a ``os.environ``, y el
    SDK de LangSmith solo mira ``os.environ``. Lo que ya está en el entorno gana
    (así ``tests/conftest.py`` puede apagar las trazas). Devuelve si quedan activas.
    """
    trazas = ConfiguracionTrazas()
    for campo in ConfiguracionTrazas.model_fields:
        valor = getattr(trazas, campo)
        if isinstance(valor, SecretStr):
            valor = valor.get_secret_value()
        if valor:
            os.environ.setdefault(f"LANGSMITH_{campo.upper()}", str(valor))
    return os.environ.get("LANGSMITH_TRACING", "").lower() == "true"
