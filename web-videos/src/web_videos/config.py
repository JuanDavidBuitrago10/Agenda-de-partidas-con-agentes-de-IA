"""Configuración desde variables de entorno con prefijo VIDEOS_ (o desde .env)."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LARGO_MINIMO_LLAVE = 32


class ErrorConfiguracion(RuntimeError):
    """Falta un valor de configuración obligatorio o no es válido."""


class Configuracion(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VIDEOS_", env_file=".env", extra="ignore")

    api_key: SecretStr | None = None
    dir_almacen: Path = Path("almacen")
    max_mb: int = Field(default=2048, gt=0)
    host: str = "127.0.0.1"
    puerto: int = Field(default=8001, gt=0, lt=65536)

    @property
    def max_bytes(self) -> int:
        return self.max_mb * 1024 * 1024

    def requerir_llave(self) -> str:
        """Devuelve la llave o falla.

        El servicio se expone a internet con ngrok: arrancar sin llave, o con una
        corta, dejaría los videos abiertos a cualquiera. Por eso no hay valor por defecto.
        """
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise ErrorConfiguracion(
                "Falta VIDEOS_API_KEY. Genérala con: uv run videos generar-llave"
            )
        llave = self.api_key.get_secret_value().strip()
        if len(llave) < LARGO_MINIMO_LLAVE:
            raise ErrorConfiguracion(
                f"VIDEOS_API_KEY debe tener al menos {LARGO_MINIMO_LLAVE} caracteres."
            )
        return llave
