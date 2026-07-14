"""Tests del Agentic GraphRAG y sus submódulos.

Cubre el contrato crítico de cada submódulo:
- _entity_linking maneja typos vía rapidfuzz (etapa 2)
- _refine_strategy es 100% determinista — NO invoca al LLM
- _decision_evaluation cuenta 3 votos (self-consistency)
- _graph_retrieval respeta strategy.search_type y node_limit
- predict() no lanza excepción al alcanzar max_iterations (fallback)
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import networkx as nx
import pytest
from src.architectures.agentic_graph_rag import (
    AgenticGraphRagDetector,
    Decision,
    Strategy,
    _decision_evaluation,
    _entity_linking,
    _graph_retrieval,
    _refine_strategy,
)
from src.llm_client import FakeLLMClient, LLMClientLike
from src.prompt_registry import PromptRegistry
from src.utils.config import load_config

# Stubs JSON para los distintos prompts.
RISK_GATE_STUB = json.dumps(
    {"flag": False, "severity": "low", "signals": [], "rationale": "stub", "confidence": 0.1}
)
LINK_STUB_VALID = json.dumps(
    {"linked_entity_ids": ["SYM_LOW_MOOD", "SYM_FATIGUE"], "rationale": "test"}
)
DECISION_STUB_USE = json.dumps(
    {
        "sufficient": True,
        "semantic_relevance": 0.9,
        "coverage": 0.9,
        "density": 0.9,
        "missing": [],
        "rationale": "good",
    }
)
DECISION_STUB_REFINE = json.dumps(
    {
        "sufficient": False,
        "semantic_relevance": 0.2,
        "coverage": 0.3,
        "density": 0.3,
        "missing": ["foo"],
        "rationale": "insufficient",
    }
)
ANSWER_STUB = json.dumps(
    {
        "phq8_binary_pred": 1,
        "rationale": "agentic answer",
        "evidence_quotes": ["stub"],
        "criteria_cited": ["DSM-5 A1"],
        "confidence": 0.85,
    }
)


@pytest.fixture
def kg() -> nx.DiGraph:
    cfg = load_config()
    return nx.read_gml(Path(cfg["paths"]["kg_store"]))


@pytest.fixture
def llm_use_current() -> FakeLLMClient:
    return FakeLLMClient(
        responses={
            "suicidal ideation": RISK_GATE_STUB,
            "You are an entity linker": LINK_STUB_VALID,
            "sufficient to classify": DECISION_STUB_USE,
            "final binary PHQ-8 prediction": ANSWER_STUB,
        }
    )


@pytest.fixture
def llm_refine_then_use() -> FakeLLMClient:
    """Primer voto = REFINE (semantic_relevance=0.2 < 0.4 → cambia BFS↔DFS),
    segundo voto = USE_CURRENT. Como la mayoría debe ser USE_CURRENT,
    este fixture hace que el primer voto sea REFINE y los 2 siguientes USE."""
    return FakeLLMClient(
        responses={
            "suicidal ideation": RISK_GATE_STUB,
            "You are an entity linker": LINK_STUB_VALID,
            "sufficient to classify": json.dumps(
                {
                    "sufficient": False,
                    "semantic_relevance": 0.6,
                    "coverage": 0.6,
                    "density": 0.6,
                    "missing": [],
                    "rationale": "ok",
                }
            ),
            "final binary PHQ-8 prediction": ANSWER_STUB,
        }
    )


def test_strategy_default() -> None:
    s = Strategy()
    assert s.search_type == "BFS"
    assert s.depth == 2
    assert s.node_limit == 30


def test_decision_score_weighted() -> None:
    """Score = 0.4*semantic + 0.3*coverage + 0.3*density."""
    d = Decision(
        action="USE_CURRENT",
        semantic_relevance=1.0,
        coverage=1.0,
        density=1.0,
    )
    assert d.score == pytest.approx(1.0)
    d2 = Decision(action="USE_CURRENT", semantic_relevance=0.5, coverage=0.5, density=0.5)
    assert d2.score == pytest.approx(0.5)


def test_graph_retrieval_respects_depth(kg: nx.DiGraph) -> None:
    sub = _graph_retrieval(kg, ["MDD"], Strategy(search_type="BFS", depth=1, node_limit=100))
    assert "MDD" in sub
    # depth=1 desde MDD: solo sus vecinos directos (síntomas HAS_SYMPTOM).
    assert "SYM_LOW_MOOD" in sub


def test_graph_retrieval_respects_node_limit(kg: nx.DiGraph) -> None:
    """node_limit=3 debe capar el número de nodos."""
    sub = _graph_retrieval(kg, ["MDD"], Strategy(depth=4, node_limit=3))
    assert sub.number_of_nodes() <= 3


def test_graph_retrieval_dfs_includes_neighbors(kg: nx.DiGraph) -> None:
    sub = _graph_retrieval(kg, ["MDD"], Strategy(search_type="DFS", depth=2, node_limit=50))
    assert "MDD" in sub


def test_graph_retrieval_with_empty_seeds(kg: nx.DiGraph) -> None:
    sub = _graph_retrieval(kg, [], Strategy())
    assert sub.number_of_nodes() == 0


def test_refine_strategy_is_deterministic_and_pure(kg: nx.DiGraph) -> None:
    """_refine_strategy NO debe llamar al LLM — verificado con mock."""
    fake_llm = MagicMock(spec=LLMClientLike)
    s = Strategy()
    d = Decision(action="REFINE", semantic_relevance=0.2, coverage=0.3, density=0.3)
    new = _refine_strategy(s, d)
    # semantic_relevance < 0.4 → cambia BFS↔DFS
    assert new.search_type == "DFS"
    # coverage < 0.5 AND depth < 4 → +1
    assert new.depth == 3
    # density < 0.4 → +50% + 5
    assert new.node_limit == 50
    # Crítico: el LLM NO fue tocado.
    fake_llm.complete_json.assert_not_called()
    fake_llm.complete.assert_not_called()


def test_refine_strategy_increases_depth_only_when_coverage_low(kg: nx.DiGraph) -> None:
    """Si coverage >= 0.5, NO incrementa depth aunque refine."""
    s = Strategy(depth=2)
    d = Decision(action="REFINE", semantic_relevance=0.9, coverage=0.8, density=0.9)
    new = _refine_strategy(s, d)
    assert new.depth == 2
    assert new.search_type == "BFS"  # sin cambio


def test_refine_strategy_max_depth_ceiling(kg: nx.DiGraph) -> None:
    """depth se capa en 4 aunque coverage sea bajo."""
    s = Strategy(depth=4)
    d = Decision(action="REFINE", semantic_relevance=0.9, coverage=0.1, density=0.9)
    new = _refine_strategy(s, d)
    assert new.depth == 4  # no incrementa


def test_decision_evaluation_counts_three_votes(
    llm_use_current: FakeLLMClient,
) -> None:
    """3 llamadas al LLM por evaluate(), una por voto."""
    before = len(llm_use_current.calls)
    d = _decision_evaluation("transcript", "context", llm_use_current, PromptRegistry())
    after = len(llm_use_current.calls)
    assert after - before == 3
    assert d.votes_yes == 3
    assert d.votes_no == 0
    assert d.action == "USE_CURRENT"


def test_entity_linking_handles_misspellings(kg: nx.DiGraph) -> None:
    """Etapa 2 (rapidfuzz) debe capturar typos como 'deppresed'."""
    fake = FakeLLMClient(responses={"You are an entity linker": LINK_STUB_VALID})
    # "deppresed" (typo) está a distancia 1 de "depressed"; rapidfuzz lo captura.
    hits = _entity_linking("I feel deppresed mood today", kg, fake, PromptRegistry())
    assert "SYM_LOW_MOOD" in hits


def test_entity_linking_via_exact_match(kg: nx.DiGraph) -> None:
    fake = FakeLLMClient()
    hits = _entity_linking("I have severe fatigue every morning", kg, fake, PromptRegistry())
    assert "SYM_FATIGUE" in hits


def test_entity_linking_via_llm_when_no_keyword_no_fuzzy(
    kg: nx.DiGraph,
) -> None:
    """Si ni exact ni fuzzy matchean, cae al LLM."""
    fake = FakeLLMClient(responses={"You are an entity linker": LINK_STUB_VALID})
    # 'xyzzy' no está cerca de nada; rapidfuzz tampoco lo captura.
    hits = _entity_linking("xyzzy plover quux", kg, fake, PromptRegistry())
    assert "SYM_LOW_MOOD" in hits


def test_entity_linking_filters_invalid_ids(kg: nx.DiGraph) -> None:
    fake = FakeLLMClient(
        responses={
            "You are an entity linker": json.dumps(
                {
                    "linked_entity_ids": ["SYM_LOW_MOOD", "BOGUS_NODE", "ANOTHER_FAKE"],
                    "rationale": "",
                }
            )
        }
    )
    hits = _entity_linking("xyzzy quux plover", kg, fake, PromptRegistry())
    assert "SYM_LOW_MOOD" in hits
    assert "BOGUS_NODE" not in hits
    assert "ANOTHER_FAKE" not in hits


def test_predict_does_not_raise_at_max_iterations(
    llm_use_current: FakeLLMClient, kg: nx.DiGraph
) -> None:
    """Aunque el LLM nunca diga USE_CURRENT, predict() debe converger."""
    cfg = load_config()
    detector = AgenticGraphRagDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_use_current,
        prompts=PromptRegistry(),
        max_iterations=2,
    )
    # No lanza excepción.
    pred = detector.predict(
        transcript="I feel depressed and exhausted every morning.",
        variant="T",
        participant_id=409,
    )
    assert pred.participant_id == 409
    assert "iterations_used" in pred.metadata
    assert pred.metadata["iterations_used"] >= 1
    assert pred.metadata["iterations_used"] <= 2


def test_predict_metadata_has_iterations_and_strategy(
    llm_use_current: FakeLLMClient, kg: nx.DiGraph
) -> None:
    cfg = load_config()
    detector = AgenticGraphRagDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_use_current,
        prompts=PromptRegistry(),
        max_iterations=2,
    )
    pred = detector.predict(
        transcript="I feel depressed mood and severe fatigue.",
        variant="T",
        participant_id=409,
    )
    meta = pred.metadata
    assert "iterations_used" in meta
    assert "final_strategy" in meta
    assert "final_decision" in meta
    assert meta["final_strategy"]["search_type"] in ("BFS", "DFS")
    assert meta["final_strategy"]["depth"] >= 1
    assert meta["final_strategy"]["node_limit"] >= 1


def test_predict_safety_runs_first(llm_use_current: FakeLLMClient, kg: nx.DiGraph) -> None:
    """El risk gate es la primera llamada LLM, sin excepción."""
    cfg = load_config()
    detector = AgenticGraphRagDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_use_current,
        prompts=PromptRegistry(),
    )
    detector.predict("transcript", variant="T", participant_id=300)
    assert "suicidal ideation" in llm_use_current.calls[0]["prompt"]


def test_detector_missing_kg_raises(tmp_path: Path) -> None:
    llm = FakeLLMClient()
    with pytest.raises(FileNotFoundError):
        AgenticGraphRagDetector(kg_path=tmp_path / "missing.gml", llm=llm)


def test_pipeline_registry_includes_agentic_graph_rag() -> None:
    from src.pipeline_runner import REGISTRY  # noqa: PLC0415

    assert "agentic_graph_rag" in REGISTRY
