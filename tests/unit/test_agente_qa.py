"""RF-10: ciclo del agente de QA con cliente y herramientas falsos."""

import ast
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from tests.unit.clientes_falsos import ClienteGuionado, pedir

from qa_historias.agentes import qa
from qa_historias.agentes.cliente import DefinicionHerramienta
from qa_historias.agentes.herramientas_qa import DEFINICIONES, ResultadoHerramienta
from qa_historias.persistencia.repositorios import HerramientaUsada, MensajeConversacion


class HerramientasFalsas:
    def __init__(self) -> None:
        self.ejecutadas: list[tuple[str, str]] = []

    @property
    def definiciones(self) -> list[DefinicionHerramienta]:
        return DEFINICIONES

    def ejecutar(self, nombre: str, argumentos_json: str) -> ResultadoHerramienta:
        self.ejecutadas.append((nombre, argumentos_json))
        return ResultadoHerramienta(
            para_el_modelo=json.dumps([{"texto": f"resultado de {nombre}"}]),
            registro=HerramientaUsada(
                nombre=nombre, argumentos=json.loads(argumentos_json), resultados=1
            ),
        )


def correr(
    cliente: ClienteGuionado,
    herramientas: HerramientasFalsas | None = None,
    previos: list[MensajeConversacion] | None = None,
    max_rondas: int = 6,
) -> list[qa.EventoAgente]:
    return list(
        qa.responder(
            "¿Qué casos tiene la HU-7?",
            previos or [],
            cliente,
            herramientas or HerramientasFalsas(),
            "modelo",
            0.0,
            500,
            max_rondas,
        )
    )


def test_respuesta_directa_en_streaming() -> None:
    eventos = correr(ClienteGuionado("No se habló de eso en las reuniones registradas."))
    textos = [e for e in eventos if isinstance(e, qa.EventoTexto)]
    assert len(textos) > 1  # llegó en trozos
    fin = eventos[-1]
    assert isinstance(fin, qa.EventoFin)
    assert fin.texto == "No se habló de eso en las reuniones registradas."
    assert fin.herramientas == []
    assert fin.rondas == 1


def test_ejecuta_las_herramientas_que_pide_el_modelo() -> None:
    herramientas = HerramientasFalsas()
    cliente = ClienteGuionado(
        [
            pedir("obtener_historia", '{"historia_id": "HU-7"}', "a"),
            pedir("buscar", '{"texto": "x"}', "b"),
        ],
        "La HU-7 tiene un caso (reunión r1, min 02:40).",
    )
    eventos = correr(cliente, herramientas)

    assert herramientas.ejecutadas == [
        ("obtener_historia", '{"historia_id": "HU-7"}'),
        ("buscar", '{"texto": "x"}'),
    ]
    usadas = [e.herramienta.nombre for e in eventos if isinstance(e, qa.EventoHerramienta)]
    assert usadas == ["obtener_historia", "buscar"]
    fin = eventos[-1]
    assert isinstance(fin, qa.EventoFin)
    assert [h.nombre for h in fin.herramientas] == ["obtener_historia", "buscar"]
    assert len(fin.consumo) == 2
    assert fin.rondas == 2

    # La segunda llamada al modelo lleva el pedido y los resultados, enlazados por id.
    segunda = cliente.llamadas[1]
    assert segunda[-3].rol == "assistant" and len(segunda[-3].llamadas) == 2
    assert (segunda[-2].rol, segunda[-2].id_llamada) == ("tool", "a")
    assert (segunda[-1].rol, segunda[-1].id_llamada) == ("tool", "b")
    assert "resultado de buscar" in segunda[-1].contenido


def test_la_ultima_ronda_no_ofrece_herramientas() -> None:
    cliente = ClienteGuionado(
        [pedir("buscar", '{"texto": "x"}')],
        [pedir("buscar", '{"texto": "y"}')],
        "Respuesta con lo que hay.",
    )
    eventos = correr(cliente, max_rondas=3)
    assert cliente.herramientas_ofrecidas[0] == [d.nombre for d in DEFINICIONES]
    assert cliente.herramientas_ofrecidas[-1] == []
    fin = eventos[-1]
    assert isinstance(fin, qa.EventoFin) and fin.rondas == 3


def test_incluye_el_historial_de_la_conversacion() -> None:
    ahora = datetime.now(UTC)
    previos = [
        MensajeConversacion(rol="usuario", texto="¿Y la HU-3?", en=ahora),
        MensajeConversacion(rol="asistente", texto="La HU-3 trata de pagos.", en=ahora),
    ]
    cliente = ClienteGuionado("Ok.")
    correr(cliente, previos=previos)
    roles = [(m.rol, m.contenido) for m in cliente.llamadas[0][1:]]
    assert roles == [
        ("user", "¿Y la HU-3?"),
        ("assistant", "La HU-3 trata de pagos."),
        ("user", "¿Qué casos tiene la HU-7?"),
    ]


# --- Prompt y frontera ----------------------------------------------------------------------


def test_prompt_de_qa() -> None:
    prompt = qa.cargar_prompt()
    assert "No se habló de eso en las reuniones registradas." in prompt
    assert "revisión" in prompt
    assert "minuto" in prompt


def test_prompt_no_filtra_el_apendice_b() -> None:
    prompt = qa.cargar_prompt()
    for pista in ("HU-18", "HU-20", "HU-21", "50.000", "Workspace", "tarjeta", "13:05"):
        assert pista not in prompt


@pytest.mark.parametrize(
    "modulo", [qa, __import__("qa_historias.agentes.herramientas_qa").agentes.herramientas_qa]
)
def test_agente_y_herramientas_no_escriben(modulo: object) -> None:
    arbol = ast.parse(Path(modulo.__file__).read_text(encoding="utf-8"))  # type: ignore[attr-defined]
    usados = {nodo.attr for nodo in ast.walk(arbol) if isinstance(nodo, ast.Attribute)}
    prohibidos = {
        "guardar_reunion",
        "guardar_eventos",
        "agregar_mensajes",
        "crear_conversacion",
        "write_text",
        "write_bytes",
    }
    assert not usados & prohibidos
