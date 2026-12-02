"""Logs estructurados en JSON (RNF-04).

Por qué existe este archivo (no está en la sección 8): todas las capas
registran eventos y RNF-04 exige el mismo formato en todas, así que la
configuración vive en un solo lugar.

Decisión: el ID de reunión viaja en una ``ContextVar``. Quien procesa una
reunión abre ``with contexto_reunion(id):`` una vez, y todas las líneas que se
emitan dentro, desde cualquier módulo, lo incluyen sin pasarlo como argumento
a cada función. Las ``ContextVar`` también funcionan con asyncio (fase 5).

Los logs van a stderr; la salida para la persona (resúmenes de la CLI) va a
stdout. Así se puede redirigir uno sin mezclarlo con el otro.
"""

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_reunion_actual: ContextVar[str | None] = ContextVar("reunion_actual", default=None)

# Atributos que trae todo LogRecord; el resto son campos extra del llamador.
_ATRIBUTOS_ESTANDAR = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


@contextmanager
def contexto_reunion(meeting_id: str) -> Iterator[None]:
    """Marca con ``reunion_id`` todas las líneas de log emitidas dentro del bloque."""
    token = _reunion_actual.set(meeting_id)
    try:
        yield
    finally:
        _reunion_actual.reset(token)


class FormateadorJson(logging.Formatter):
    """Una línea JSON por evento. Los ``extra={...}`` del llamador se agregan como campos."""

    def format(self, record: logging.LogRecord) -> str:
        timeline: dict[str, Any] = {
            "en": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "nivel": record.levelname,
            "logger": record.name,
            "reunion_id": _reunion_actual.get(),
            "mensaje": record.getMessage(),
        }
        for clave, valor in vars(record).items():
            if clave not in _ATRIBUTOS_ESTANDAR and clave not in timeline:
                timeline[clave] = valor
        if record.exc_info:
            timeline["excepcion"] = self.formatException(record.exc_info)
        return json.dumps(timeline, ensure_ascii=False, default=str)


def configurar_logs(nivel: str = "INFO") -> None:
    """Instala el formateador JSON en el logger del paquete. Llamar una vez al arrancar."""
    manejador = logging.StreamHandler(sys.stderr)
    manejador.setFormatter(FormateadorJson())
    logger = logging.getLogger("qa_stories")
    logger.handlers = [manejador]
    logger.setLevel(nivel.upper())
    logger.propagate = False
