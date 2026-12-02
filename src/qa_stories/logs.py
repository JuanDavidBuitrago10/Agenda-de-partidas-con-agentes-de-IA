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

_current_meeting: ContextVar[str | None] = ContextVar("reunion_actual", default=None)

# Atributos que trae todo LogRecord; el resto son campos extra del llamador.
_STANDARD_ATTRIBUTES = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


@contextmanager
def meeting_context(meeting_id: str) -> Iterator[None]:
    """Marca con ``reunion_id`` todas las líneas de log emitidas dentro del bloque."""
    token = _current_meeting.set(meeting_id)
    try:
        yield
    finally:
        _current_meeting.reset(token)


class JsonFormatter(logging.Formatter):
    """Una línea JSON por evento. Los ``extra={...}`` del llamador se agregan como campos."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "at": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "meeting_id": _current_meeting.get(),
            "message": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRIBUTES and key not in entry:
                entry[key] = value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Instala el formateador JSON en el logger del paquete. Llamar una vez al arrancar."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("qa_stories")
    logger.handlers = [handler]
    logger.setLevel(level.upper())
    logger.propagate = False
