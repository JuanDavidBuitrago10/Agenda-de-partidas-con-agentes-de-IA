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

Además, si hay archivo configurado, las mismas líneas van a un archivo con
rotación diaria (``TimedRotatingFileHandler``), para poder revisar después qué
pasó con una reunión. Decisiones:

- Un archivo por comando (``qa-serve.log``, ``qa-run.log``…): el handler no es
  seguro entre procesos, y ``qa serve`` suele correr mientras otra terminal
  lanza ``qa run``. Dos copias del mismo comando a la vez sí comparten archivo
  (aceptado: solo afecta la rotación de ese día).
- Rota a medianoche UTC, igual que el ``at`` de las líneas.
- Si el archivo no se puede abrir, se sigue solo con stderr: perder el archivo
  no debe impedir procesar una reunión.
"""

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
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


def command_log_file(base: Path, command: str) -> Path:
    """The file of one CLI command: ``logs/qa.log`` + ``serve`` → ``logs/qa-serve.log``."""
    return base.with_name(f"{base.stem}-{command}{base.suffix}")


def configure_logging(
    level: str = "INFO", file: Path | None = None, days: int = 14
) -> TimedRotatingFileHandler | None:
    """Instala el formateador JSON en el logger del paquete. Llamar una vez al arrancar.

    Devuelve el handler de archivo (o ``None``) para que ``qa serve`` lo comparta
    con los logs de uvicorn.
    """
    formatter = JsonFormatter()
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    handlers: list[logging.Handler] = [stream_handler]
    file_handler: TimedRotatingFileHandler | None = None
    file_error: OSError | None = None
    if file is not None:
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = TimedRotatingFileHandler(
                file, when="midnight", utc=True, backupCount=days, encoding="utf-8"
            )
        except OSError as error:
            file_error = error
        else:
            file_handler.setFormatter(formatter)
            handlers.append(file_handler)

    logger = logging.getLogger("qa_stories")
    # Replacing (not appending) keeps a second call from duplicating lines; closing
    # releases the previous file.
    for old in logger.handlers:
        old.close()
    logger.handlers = handlers
    logger.setLevel(level.upper())
    logger.propagate = False
    if file_error is not None:
        logger.warning(
            "no se pudo abrir el archivo de log; se sigue solo por stderr",
            extra={"log_file": str(file), "error": str(file_error)},
        )
    return file_handler
