"""Herramientas del agente de QA (RF-10). **Todas son de solo lectura.**

El agente decide cuál usar y con qué argumentos; este módulo las ejecuta.
Solo lectura, en dos capas:

1. Ninguna herramienta llama a funciones de escritura de ``repositorios``.
2. Cada ejecución corre dentro de una transacción ``READ ONLY`` de Postgres: si
   por error una consulta intentara escribir, la base la rechazaría.

Los argumentos que manda el modelo se validan con Pydantic. Si son inválidos o
la herramienta no existe, se le devuelve el error **al modelo** (para que
corrija) en lugar de romper la conversación.
"""

import json
from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from qa_historias.agentes.cliente import DefinicionHerramienta
from qa_historias.dominio.modelos import PATRON_HISTORIA_ID
from qa_historias.persistencia import repositorios
from qa_historias.persistencia.embeddings import GeneradorEmbeddings
from qa_historias.persistencia.repositorios import Conexion, HerramientaUsada

# --- Argumentos ----------------------------------------------------------------------


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArgsListarHistorias(_Args):
    pass


class ArgsHistoria(_Args):
    historia_id: str = Field(pattern=PATRON_HISTORIA_ID, description="ID como HU-20")


class ArgsBuscar(_Args):
    texto: str = Field(min_length=1, description="Qué buscar, en lenguaje natural")
    historia_id: str | None = Field(
        default=None, pattern=PATRON_HISTORIA_ID, description="Limitar a una historia"
    )
    reunion_id: str | None = Field(default=None, description="Limitar a una reunión")
    tipo: Literal["voz", "pantalla", "registro"] | None = Field(
        default=None,
        description="voz: lo dicho; pantalla: lo mostrado; registro: resumen y casos por historia",
    )
    limite: int = Field(default=8, ge=1, le=20)


class ResultadoHerramienta(BaseModel):
    """Lo que vuelve al modelo (texto JSON) y lo que se registra junto a la respuesta."""

    para_el_modelo: str
    registro: HerramientaUsada


class EjecutorHerramientas(Protocol):
    """Lo que el agente necesita de sus herramientas. Las pruebas usan uno falso."""

    @property
    def definiciones(self) -> list[DefinicionHerramienta]: ...

    def ejecutar(self, nombre: str, argumentos_json: str) -> ResultadoHerramienta: ...


# --- Definiciones que ve el modelo -----------------------------------------------------------

_DESCRIPCIONES: dict[str, tuple[str, type[_Args]]] = {
    "listar_historias": (
        "Lista todas las historias de usuario registradas, con las reuniones donde se "
        "discutieron y si alguna está marcada para revisión.",
        ArgsListarHistorias,
    ),
    "obtener_historia": (
        "Devuelve el registro completo de una historia en cada reunión: segmentos, resumen, "
        "comportamiento esperado, casos de prueba con su minuto, casos borde, preguntas "
        "abiertas, confianza y si está marcado para revisión.",
        ArgsHistoria,
    ),
    "buscar": (
        "Búsqueda semántica en lo dicho y mostrado en las reuniones (y en los tramos que no "
        "se asignaron a ninguna historia). Devuelve fragmentos con reunión, fecha, minuto e "
        "historia (null si no se asignó a ninguna).",
        ArgsBuscar,
    ),
    "ver_capturas": (
        "Lista las capturas de pantalla clave de una historia, con reunión, minuto y descripción.",
        ArgsHistoria,
    ),
}


def _esquema(modelo: type[_Args]) -> dict[str, Any]:
    esquema = modelo.model_json_schema()
    esquema.pop("title", None)
    return esquema


DEFINICIONES = [
    DefinicionHerramienta(nombre=nombre, descripcion=descripcion, parametros=_esquema(args))
    for nombre, (descripcion, args) in _DESCRIPCIONES.items()
]


# --- Implementación ---------------------------------------------------------------------------


class HerramientasQA:
    def __init__(self, conexion: Conexion, embeddings: GeneradorEmbeddings) -> None:
        self._conexion = conexion
        self._embeddings = embeddings

    @property
    def definiciones(self) -> list[DefinicionHerramienta]:
        return DEFINICIONES

    def ejecutar(self, nombre: str, argumentos_json: str) -> ResultadoHerramienta:
        try:
            crudos = json.loads(argumentos_json or "{}")
        except json.JSONDecodeError as error:
            return _error(nombre, {}, f"Los argumentos no son JSON válido: {error}")
        if not isinstance(crudos, dict):
            return _error(nombre, {}, "Los argumentos deben ser un objeto JSON")

        implementaciones: dict[str, Callable[[Any], Any]] = {
            "listar_historias": self._listar_historias,
            "obtener_historia": self._obtener_historia,
            "buscar": self._buscar,
            "ver_capturas": self._ver_capturas,
        }
        if nombre not in implementaciones:
            return _error(nombre, crudos, f"No existe la herramienta {nombre!r}")
        try:
            argumentos = _DESCRIPCIONES[nombre][1].model_validate(crudos)
        except ValidationError as error:
            return _error(nombre, crudos, f"Argumentos inválidos: {error.errors()}")

        with self._conexion.transaction():
            self._conexion.execute("SET TRANSACTION READ ONLY")
            resultado = implementaciones[nombre](argumentos)

        cantidad = len(resultado) if isinstance(resultado, list) else None
        if isinstance(resultado, dict) and "registros" in resultado:
            cantidad = len(resultado["registros"])
        return ResultadoHerramienta(
            para_el_modelo=json.dumps(resultado, ensure_ascii=False, default=str),
            registro=HerramientaUsada(
                nombre=nombre,
                argumentos=argumentos.model_dump(exclude_none=True),
                resultados=cantidad,
            ),
        )

    def _listar_historias(self, _: ArgsListarHistorias) -> list[dict[str, Any]]:
        return [h.model_dump(mode="json") for h in repositorios.listar_historias(self._conexion)]

    def _obtener_historia(self, args: ArgsHistoria) -> dict[str, Any]:
        registros = repositorios.obtener_registros(self._conexion, args.historia_id)
        if not registros:
            return {
                "historia_id": args.historia_id,
                "registros": [],
                "nota": "Esa historia no está en las reuniones registradas.",
            }
        return {
            "historia_id": args.historia_id,
            "registros": [r.model_dump(mode="json") for r in registros],
        }

    def _buscar(self, args: ArgsBuscar) -> list[dict[str, Any]]:
        [vector] = self._embeddings.generar([args.texto])
        encontrados = repositorios.buscar(
            self._conexion,
            vector,
            self._embeddings.modelo,
            limite=args.limite,
            historia_id=args.historia_id,
            reunion_id=args.reunion_id,
            tipo=args.tipo,
        )
        return [f.model_dump(mode="json") for f in encontrados]

    def _ver_capturas(self, args: ArgsHistoria) -> list[dict[str, Any]]:
        capturas = repositorios.obtener_capturas(self._conexion, args.historia_id)
        return [c.model_dump(mode="json") for c in capturas]


def _error(nombre: str, argumentos: dict[str, Any], mensaje: str) -> ResultadoHerramienta:
    return ResultadoHerramienta(
        para_el_modelo=json.dumps({"error": mensaje}, ensure_ascii=False),
        registro=HerramientaUsada(nombre=nombre, argumentos=argumentos, error=mensaje),
    )
