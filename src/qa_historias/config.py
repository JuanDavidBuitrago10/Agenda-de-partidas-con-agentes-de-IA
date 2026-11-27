"""Configuración del proyecto con pydantic-settings (RNF-02, RNF-03).

Decisiones:

- Todo se lee de variables de entorno con prefijo ``QA_`` (o de un archivo
  ``.env`` local, que nunca se versiona). El prefijo evita choques con
  variables de otras herramientas.
- RNF-03 prohíbe escribir nombres de modelos en el código. Por eso los campos
  de modelos **no tienen valor por defecto real**: valen ``None`` y quien los
  use llama a :meth:`Configuracion.requerir`, que falla con un mensaje claro si
  falta la variable. Los valores sugeridos viven solo en ``.env.example``.
- Las llaves de API se agregarán como ``SecretStr`` cuando se elija el
  proveedor (fase 3), para que no aparezcan en logs ni en ``repr``.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Modo = Literal["simulado", "real"]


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
