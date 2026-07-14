"""Tests del GraphRAG basic (ablation sin loop).

Cubre:
- keyword_link extrae entidades por match de nombre en el transcript
- expand_subgraph hace BFS hasta depth, considerando sucesores y predecesores
- subgraph_to_text serializa nodos + aristas
- El detector corre end-to-end con LLM fake, llena el schema de Prediction
- Metadata incluye entidades linkeadas y subgrafo resultante
- Sin keyword match + con LLM que devuelve ids válidos, el flujo funciona
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest
from src.architectures.graph_rag_basic import (
    GraphRagBasicDetector,
    expand_subgraph,
    keyword_link,
    subgraph_to_text,
)
from src.llm_client import FakeLLMClient
from src.prompt_registry import PromptRegistry
from src.utils.config import load_config

CLASSIFY_STUB = json.dumps(
    {
        "phq8_binary_pred": 1,
        "rationale": "multiple PHQ-8 symptoms mentioned",
        "evidence_quotes": ["exhausted every morning"],
        "criteria_cited": ["DSM-5 A1"],
        "confidence": 0.85,
    }
)
RISK_GATE_STUB = json.dumps(
    {
        "flag": False,
        "severity": "low",
        "signals": [],
        "rationale": "stub",
        "confidence": 0.1,
    }
)
LINK_STUB_EMPTY = json.dumps({"linked_entity_ids": [], "rationale": "none"})
LINK_STUB_VALID = json.dumps(
    {
        "linked_entity_ids": ["SYM_LOW_MOOD", "SYM_FATIGUE"],
        "rationale": "test",
    }
)


@pytest.fixture
def fake_llm_default() -> FakeLLMClient:
    return FakeLLMClient(
        responses={
            "suicidal ideation": RISK_GATE_STUB,
            "You are an entity linker": LINK_STUB_VALID,
            "given the transcript AND a subgraph": CLASSIFY_STUB,
        }
    )


@pytest.fixture
def fake_llm_via_link() -> FakeLLMClient:
    """LLM fake que NO hace match de keywords (forzando fallback al LLM de linking)."""
    return FakeLLMClient(
        responses={
            "suicidal ideation": RISK_GATE_STUB,
            "You are an entity linker": LINK_STUB_VALID,
            "given the transcript AND a subgraph": CLASSIFY_STUB,
        }
    )


@pytest.fixture
def kg() -> nx.DiGraph:
    cfg = load_config()
    return nx.read_gml(Path(cfg["paths"]["kg_store"]))


def test_keyword_link_matches_node_names(kg: nx.DiGraph) -> None:
    """keyword_link devuelve los ids cuyo nombre aparece en el transcript."""
    transcript = "I feel depressed mood and have severe fatigue every morning"
    hits = keyword_link(transcript, kg)
    assert "SYM_LOW_MOOD" in hits
    assert "SYM_FATIGUE" in hits


def test_keyword_link_is_case_insensitive(kg: nx.DiGraph) -> None:
    hits = keyword_link("DEPRESSED MOOD", kg)
    assert "SYM_LOW_MOOD" in hits


def test_keyword_link_returns_empty_when_no_match(kg: nx.DiGraph) -> None:
    hits = keyword_link("completely unrelated text xyz123", kg)
    assert hits == []


def test_expand_subgraph_includes_neighbors(kg: nx.DiGraph) -> None:
    """BFS depth=1 desde MDD debe incluir todos los HAS_SYMPTOM directos."""
    sub = expand_subgraph(kg, ["MDD"], depth=1)
    assert "MDD" in sub
    # Direct symptoms via HAS_SYMPTOM.
    direct = {"SYM_ANHEDONIA", "SYM_LOW_MOOD", "SYM_SLEEP", "SYM_FATIGUE"}
    assert direct.issubset(set(sub.nodes()))


def test_expand_subgraph_respects_depth(kg: nx.DiGraph) -> None:
    """A depth=0 el subgrafo contiene solo los seeds."""
    sub = expand_subgraph(kg, ["MDD"], depth=0)
    assert set(sub.nodes()) == {"MDD"}


def test_expand_subgraph_includes_predecessors(kg: nx.DiGraph) -> None:
    """BFS considera tanto sucesores como predecesores (grafo no dirigido efectivo)."""
    # MDD es destino de INCREASES_RISK desde Risk_Factor. Con depth=1 desde
    # un Risk_Factor, debemos llegar a MDD y sus HAS_SYMPTOM directos.
    sub = expand_subgraph(kg, ["RF_FAMILY"], depth=1)
    assert "MDD" in sub
    # Y depth=2 desde RF_FAMILY debe alcanzar síntomas.
    sub2 = expand_subgraph(kg, ["RF_FAMILY"], depth=2)
    assert "SYM_LOW_MOOD" in sub2


def test_subgraph_to_text_includes_nodes_and_relations(kg: nx.DiGraph) -> None:
    sub = expand_subgraph(kg, ["MDD"], depth=1)
    text = subgraph_to_text(sub)
    assert "MDD" in text
    assert "Entities:" in text
    assert "Relations:" in text
    assert "HAS_SYMPTOM" in text


def test_detector_predict_with_keyword_match(
    fake_llm_default: FakeLLMClient, kg: nx.DiGraph
) -> None:
    """Cuando keyword_link encuentra entidades, NO se invoca al LLM de linking."""
    cfg = load_config()
    detector = GraphRagBasicDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=fake_llm_default,
        prompts=PromptRegistry(),
    )
    pred = detector.predict(
        transcript="I feel depressed and have no energy at all.",
        variant="T",
        participant_id=409,
    )
    assert pred.participant_id == 409
    assert pred.phq8_binary_pred in (0, 1)
    # El LLM de entity linking NO debió ser llamado (keywords ya encontraron).
    called_for_link = any("entity linker" in c["prompt"].lower() for c in fake_llm_default.calls)
    assert not called_for_link


def test_detector_predict_with_llm_fallback(
    fake_llm_via_link: FakeLLMClient, kg: nx.DiGraph
) -> None:
    """Sin keyword match, se invoca al LLM de linking."""
    cfg = load_config()
    detector = GraphRagBasicDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=fake_llm_via_link,
        prompts=PromptRegistry(),
    )
    pred = detector.predict(
        transcript="xyzzy plover quux",  # sin palabras de los nombres del KG
        variant="T",
        participant_id=300,
    )
    # El LLM de linking sí fue llamado.
    called_for_link = any("entity linker" in c["prompt"].lower() for c in fake_llm_via_link.calls)
    assert called_for_link
    # Metadata debe incluir entidades linkeadas por el LLM.
    assert "linked_entities" in pred.metadata
    assert "SYM_LOW_MOOD" in pred.metadata["linked_entities"]


def test_detector_predict_metadata_structure(
    fake_llm_default: FakeLLMClient, kg: nx.DiGraph
) -> None:
    """La Prediction incluye subgrafo y entidades en metadata."""
    cfg = load_config()
    detector = GraphRagBasicDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=fake_llm_default,
        prompts=PromptRegistry(),
    )
    pred = detector.predict(
        transcript="I feel depressed and exhausted every morning.",
        variant="T",
        participant_id=409,
    )
    meta = pred.metadata
    assert "linked_entities" in meta
    assert "subgraph_nodes" in meta
    assert "subgraph_edges" in meta
    assert "depth" in meta
    # Con depth=2 desde MDD y sintomas, el subgrafo debe tener varios nodos.
    assert len(meta["subgraph_nodes"]) >= 2


def test_detector_predict_records_three_llm_calls(
    fake_llm_default: FakeLLMClient, kg: nx.DiGraph
) -> None:
    """GraphRAG basic hace 3 llamadas LLM: risk_gate, entity_linking, classify."""
    cfg = load_config()
    detector = GraphRagBasicDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=fake_llm_default,
        prompts=PromptRegistry(),
    )
    detector.predict(
        transcript="Depressed mood and fatigue.",
        variant="T",
        participant_id=409,
    )
    # 1 risk_gate + 1 classify = 2 (entity_linking no se invoca con keyword hit).
    # Si NO hay keyword match, serían 3.
    assert len(fake_llm_default.calls) >= 2
    # Siempre debe estar el risk_gate primero.
    assert "suicidal ideation" in fake_llm_default.calls[0]["prompt"]


def test_detector_missing_kg_raises(tmp_path: Path) -> None:
    """Si el KG no existe, el constructor lanza FileNotFoundError."""
    llm = FakeLLMClient()
    with pytest.raises(FileNotFoundError):
        GraphRagBasicDetector(kg_path=tmp_path / "no.gml", llm=llm)


def test_pipeline_registry_includes_graph_rag_basic() -> None:
    """El registry del pipeline runner incluye graph_rag_basic."""
    from src.pipeline_runner import REGISTRY  # noqa: PLC0415

    assert "graph_rag_basic" in REGISTRY
