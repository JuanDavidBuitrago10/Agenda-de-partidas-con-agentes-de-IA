"""Models the orchestrator may choose from, and what a question may spend on them.

The QA agent decides *which* specialist to call and *which model* that specialist
uses, case by case. The code decides the limits it cannot cross:

- **Only models from the catalog** (``QA_CATALOGO_MODELOS``), each with what it can
  do (``text``, ``vision``, ``transcription``), a cost tier and when to use it. A
  model asked for a capability it lacks, or not in the catalog, is refused with a
  message the agent can act on.
- **A budget per question**: at most ``QA_MAX_CONSULTAS_ESPECIALISTAS`` specialist
  calls and ``QA_MAX_USD_ESPECIALISTAS`` dollars. Calls run in parallel threads, so
  the counters are guarded by a lock.

Model names live in the ``.env``, never in the code (RNF-03).
"""

import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from qa_stories.config import reject_free_model

Capability = Literal["text", "vision", "transcription"]
Tier = Literal["economico", "balanceado", "potente"]

CAPABILITY_NAMES: dict[Capability, str] = {
    "text": "texto",
    "vision": "imágenes",
    "transcription": "transcripción de audio",
}


class CatalogModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=3, description="Slug de OpenRouter")
    capabilities: list[Capability] = Field(min_length=1)
    tier: Tier
    use_for: str = Field(min_length=3, description="Cuándo conviene, en palabras del equipo")


class CatalogError(ValueError):
    """The catalog in the .env is not valid JSON or does not follow the contract."""


class UnknownModel(ValueError):
    """The agent asked for a model that is not in the catalog or lacks the capability."""


class BudgetExceeded(RuntimeError):
    """The question already used its specialist calls or dollars."""


_ENTRIES = TypeAdapter(list[CatalogModel])


class ModelCatalog:
    def __init__(self, models: list[CatalogModel]) -> None:
        self.models = models

    @classmethod
    def from_json(cls, raw: str) -> "ModelCatalog":
        try:
            models = _ENTRIES.validate_json(raw)
        except ValidationError as error:
            raise CatalogError(
                f"QA_CATALOGO_MODELOS no es válido. Revisa .env.example.\n{error}"
            ) from error
        ids = [m.id for m in models]
        if len(set(ids)) != len(ids):
            raise CatalogError("QA_CATALOGO_MODELOS repite un modelo")
        for model_id in ids:
            try:
                reject_free_model(model_id, "QA_CATALOGO_MODELOS")
            except ValueError as error:
                raise CatalogError(str(error)) from error
        return cls(models)

    def with_capability(self, capability: Capability) -> list[CatalogModel]:
        return [m for m in self.models if capability in m.capabilities]

    def choose(self, model_id: str | None, capability: Capability) -> CatalogModel:
        """The requested model, checked; without one, the cheapest that can do it."""
        able = self.with_capability(capability)
        if not able:
            raise UnknownModel(f"El catálogo no tiene modelos de {CAPABILITY_NAMES[capability]}.")
        if model_id is None:
            order: list[Tier] = ["economico", "balanceado", "potente"]
            return min(able, key=lambda m: order.index(m.tier))
        for model in able:
            if model.id == model_id:
                return model
        options = ", ".join(m.id for m in able)
        raise UnknownModel(
            f"{model_id} no está en el catálogo para {CAPABILITY_NAMES[capability]}. "
            f"Opciones: {options}."
        )

    def describe(self, capabilities: list[Capability]) -> str:
        """Markdown table for the agent's prompt: what each usable model is for."""
        rows = [
            f"| `{m.id}` | {', '.join(CAPABILITY_NAMES[c] for c in m.capabilities)} "
            f"| {m.tier} | {m.use_for} |"
            for m in self.models
            if any(c in m.capabilities for c in capabilities)
        ]
        if not rows:
            return ""
        return (
            "| Modelo | Puede | Costo | Cuándo usarlo |\n| --- | --- | --- | --- |\n"
            + "\n".join(rows)
        )


class SpecialistBudget:
    """Calls and dollars a single question may spend on specialists."""

    def __init__(self, max_calls: int, max_usd: float) -> None:
        self.max_calls = max_calls
        self.max_usd = max_usd
        self.calls = 0
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def reserve(self) -> None:
        """Takes one call before making it; refuses if the budget is used up."""
        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(
                    f"Se usaron las {self.max_calls} consultas a especialistas de esta "
                    "pregunta. Responde con lo que ya tienes."
                )
            if self.spent_usd >= self.max_usd:
                raise BudgetExceeded(
                    f"Se gastó el presupuesto de especialistas de esta pregunta "
                    f"(USD {self.max_usd:.2f}). Responde con lo que ya tienes."
                )
            self.calls += 1

    def spend(self, usd: float | None) -> None:
        if usd:
            with self._lock:
                self.spent_usd += usd

    def remaining(self) -> str:
        with self._lock:
            return (
                f"{self.max_calls - self.calls} consulta(s) y "
                f"USD {max(0.0, self.max_usd - self.spent_usd):.2f}"
            )
