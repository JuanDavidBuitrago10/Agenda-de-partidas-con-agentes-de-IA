"""Phase 5: the catalog of models the orchestrator may choose from, and its budget."""

import json
import threading

import pytest

from qa_stories.agents.model_catalog import (
    BudgetExceeded,
    CatalogError,
    ModelCatalog,
    SpecialistBudget,
    UnknownModel,
)

ENTRIES = [
    {"id": "v/cheap", "capabilities": ["vision", "text"], "tier": "economico", "use_for": "simple"},
    {"id": "v/strong", "capabilities": ["vision"], "tier": "potente", "use_for": "difícil"},
    {"id": "v/mid", "capabilities": ["vision"], "tier": "balanceado", "use_for": "tablas"},
    {"id": "a/stt", "capabilities": ["transcription"], "tier": "balanceado", "use_for": "audio"},
]


def catalog(entries: list[dict[str, object]] = ENTRIES) -> ModelCatalog:
    return ModelCatalog.from_json(json.dumps(entries))


def test_reads_the_catalog_from_json() -> None:
    assert [m.id for m in catalog().models] == ["v/cheap", "v/strong", "v/mid", "a/stt"]


@pytest.mark.parametrize(
    "raw",
    [
        "no es json",
        json.dumps([{"id": "x/y", "capabilities": ["smell"], "tier": "economico", "use_for": "a"}]),
        json.dumps([{"id": "x/y", "capabilities": [], "tier": "economico", "use_for": "abc"}]),
        json.dumps([{**ENTRIES[0], "price": 1}]),
        json.dumps([ENTRIES[0], ENTRIES[0]]),
    ],
)
def test_an_invalid_catalog_is_rejected_with_its_variable(raw: str) -> None:
    with pytest.raises(CatalogError, match="QA_CATALOGO_MODELOS"):
        ModelCatalog.from_json(raw)


def test_choose_checks_the_requested_model_and_its_capability() -> None:
    assert catalog().choose("v/strong", "vision").id == "v/strong"
    with pytest.raises(UnknownModel, match="Opciones: v/cheap, v/strong, v/mid"):
        catalog().choose("a/stt", "vision")
    with pytest.raises(UnknownModel, match="no está en el catálogo"):
        catalog().choose("otro/modelo", "vision")


def test_without_a_model_the_cheapest_able_one_is_used() -> None:
    assert catalog().choose(None, "vision").id == "v/cheap"
    assert catalog().choose(None, "transcription").id == "a/stt"


def test_a_capability_nobody_has_is_reported() -> None:
    with pytest.raises(UnknownModel, match="transcripción"):
        catalog(ENTRIES[:1]).choose(None, "transcription")


def test_describe_lists_only_the_enabled_capabilities() -> None:
    table = catalog().describe(["transcription"])
    assert "`a/stt`" in table and "v/cheap" not in table
    assert catalog().describe([]) == ""


def test_budget_counts_calls_and_dollars() -> None:
    budget = SpecialistBudget(max_calls=2, max_usd=1.0)
    budget.reserve()
    budget.spend(0.4)
    budget.reserve()
    assert budget.remaining() == "0 consulta(s) y USD 0.60"
    with pytest.raises(BudgetExceeded, match="2 consultas"):
        budget.reserve()


def test_budget_stops_when_the_dollars_run_out() -> None:
    budget = SpecialistBudget(max_calls=10, max_usd=0.1)
    budget.reserve()
    budget.spend(0.15)
    with pytest.raises(BudgetExceeded, match="USD 0.10"):
        budget.reserve()


def test_budget_holds_under_parallel_calls() -> None:
    budget = SpecialistBudget(max_calls=5, max_usd=10)
    granted: list[int] = []

    def take() -> None:
        try:
            budget.reserve()
            granted.append(1)
        except BudgetExceeded:
            pass

    threads = [threading.Thread(target=take) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(granted) == 5


def test_the_catalog_rejects_free_models() -> None:
    import json

    from qa_stories.agents.model_catalog import CatalogError, ModelCatalog

    raw = json.dumps(
        [{"id": "x/y:free", "capabilities": ["text"], "tier": "economico", "use_for": "todo"}]
    )
    with pytest.raises(CatalogError, match="modelo gratuito"):
        ModelCatalog.from_json(raw)
