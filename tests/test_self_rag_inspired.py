"""Tests del SelfRagInspiredDetector.

Cubre:
- Parseo tolerante de yes/no y relevant/irrelevant
- Flujo completo con retrieve=yes
- Flujo con retrieve=no (salta retrieval)
- Critique ajusta la confianza
- Safety gate corre primero
- Metadata incluye retrieve_decision y critique
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.architectures import self_rag_inspired as self_rag_mod
from src.architectures.self_rag_inspired import (
    SelfRagInspiredDetector,
    _parse_relevant,
    _parse_yes_no,
)
from src.embeddings import FakeEmbedder
from src.llm_client import FakeLLMClient
from src.prompt_registry import PromptRegistry
from src.utils.config import load_config

RISK_GATE_STUB = json.dumps(
    {"flag": False, "severity": "low", "signals": [], "rationale": "stub", "confidence": 0.1}
)
CLASSIFY_STUB = json.dumps(
    {
        "phq8_binary_pred": 1,
        "rationale": "self-rag draft",
        "evidence_quotes": ["x"],
        "criteria_cited": ["DSM-5 A1"],
        "confidence": 0.7,
    }
)
CRITIQUE_STUB_SUPPORTED = json.dumps({"supported": True, "issues": [], "revised_confidence": 0.85})
CRITIQUE_STUB_UNSUPPORTED = json.dumps(
    {"supported": False, "issues": ["vague rationale"], "revised_confidence": 0.4}
)


@pytest.fixture
def llm_retrieve_yes() -> FakeLLMClient:
    return FakeLLMClient(
        responses={
            "suicidal ideation": RISK_GATE_STUB,
            "need to retrieve": "yes",
            "retrieved passage relevant": "relevant",
            "shows symptoms consistent with": CLASSIFY_STUB,
            "Critique the following": CRITIQUE_STUB_SUPPORTED,
        }
    )


@pytest.fixture
def llm_retrieve_no() -> FakeLLMClient:
    return FakeLLMClient(
        responses={
            "suicidal ideation": RISK_GATE_STUB,
            "need to retrieve": "no",
            "shows symptoms consistent with": CLASSIFY_STUB,
            "Critique the following": CRITIQUE_STUB_SUPPORTED,
        }
    )


@pytest.fixture
def llm_critique_unsupported() -> FakeLLMClient:
    return FakeLLMClient(
        responses={
            "suicidal ideation": RISK_GATE_STUB,
            "need to retrieve": "yes",
            "retrieved passage relevant": "relevant",
            "shows symptoms consistent with": CLASSIFY_STUB,
            "Critique the following": CRITIQUE_STUB_UNSUPPORTED,
        }
    )


def test_parse_yes_no_lowercase() -> None:
    assert _parse_yes_no("yes") is True
    assert _parse_yes_no("no") is False
    assert _parse_yes_no("YES") is True
    assert _parse_yes_no("  no  ") is False


def test_parse_relevant_lowercase() -> None:
    assert _parse_relevant("relevant") is True
    assert _parse_relevant("irrelevant") is False
    assert _parse_relevant("RELEVANT") is True


def test_detector_retrieve_yes_flow(llm_retrieve_yes: FakeLLMClient) -> None:
    cfg = load_config()
    detector = SelfRagInspiredDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_retrieve_yes,
        embedder=FakeEmbedder(dim=64),
        prompts=PromptRegistry(),
    )
    pred = detector.predict(
        transcript="I feel depressed and exhausted.", variant="T", participant_id=300
    )
    assert pred.participant_id == 300
    assert pred.phq8_binary_pred == 1
    # retrieve_decision = yes → context_docs no vacío.
    assert pred.metadata["retrieve_decision"] == "yes"
    assert len(pred.metadata["context_docs"]) > 0
    # Confidence es la revisada por el critique (0.85), no la del draft (0.7).
    assert pred.confidence == 0.85
    # Critique marca supported.
    assert pred.metadata["critique_supported"] is True


def test_detector_retrieve_no_flow(llm_retrieve_no: FakeLLMClient) -> None:
    cfg = load_config()
    detector = SelfRagInspiredDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_retrieve_no,
        embedder=FakeEmbedder(dim=64),
        prompts=PromptRegistry(),
    )
    pred = detector.predict(transcript="Some transcript.", variant="T", participant_id=300)
    assert pred.metadata["retrieve_decision"] == "no"
    # Sin retrieve → context_docs vacío.
    assert pred.metadata["context_docs"] == []
    # Aún así, el flujo produce una predicción válida.
    assert pred.phq8_binary_pred in (0, 1)


def test_detector_critique_lowers_confidence(
    llm_critique_unsupported: FakeLLMClient,
) -> None:
    cfg = load_config()
    detector = SelfRagInspiredDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_critique_unsupported,
        embedder=FakeEmbedder(dim=64),
        prompts=PromptRegistry(),
    )
    pred = detector.predict(transcript="I feel depressed.", variant="T", participant_id=300)
    assert pred.metadata["critique_supported"] is False
    # Confidence revisada es 0.4 (la del critique), no la del draft (0.7).
    assert pred.confidence == 0.4
    assert "vague rationale" in pred.metadata["critique_issues"]


def test_detector_safety_runs_first(llm_retrieve_yes: FakeLLMClient) -> None:
    cfg = load_config()
    detector = SelfRagInspiredDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_retrieve_yes,
        embedder=FakeEmbedder(dim=64),
        prompts=PromptRegistry(),
    )
    detector.predict("transcript", variant="T", participant_id=300)
    # La primera llamada debe ser el risk gate.
    assert "suicidal ideation" in llm_retrieve_yes.calls[0]["prompt"]


def test_detector_records_four_llm_calls_when_retrieving(
    llm_retrieve_yes: FakeLLMClient,
) -> None:
    cfg = load_config()
    detector = SelfRagInspiredDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_retrieve_yes,
        embedder=FakeEmbedder(dim=64),
        prompts=PromptRegistry(),
    )
    detector.predict("transcript", variant="T", participant_id=300)
    # risk_gate + retrieve_decision + top_k relevance + classify + critique
    # = 1 + 1 + top_k + 1 + 1 >= 4
    assert len(llm_retrieve_yes.calls) >= 4


def test_detector_metadata_structure(llm_retrieve_yes: FakeLLMClient) -> None:
    cfg = load_config()
    detector = SelfRagInspiredDetector(
        kg_path=Path(cfg["paths"]["kg_store"]),
        llm=llm_retrieve_yes,
        embedder=FakeEmbedder(dim=64),
        prompts=PromptRegistry(),
    )
    pred = detector.predict("transcript", variant="T", participant_id=300)
    meta = pred.metadata
    assert "retrieve_decision" in meta
    assert "context_docs" in meta
    assert "critique_supported" in meta
    assert "critique_issues" in meta


def test_detector_missing_kg_raises(tmp_path: Path) -> None:
    llm = FakeLLMClient()
    with pytest.raises(FileNotFoundError):
        SelfRagInspiredDetector(kg_path=tmp_path / "no.gml", llm=llm, embedder=FakeEmbedder(dim=8))


def test_pipeline_registry_includes_self_rag_inspired() -> None:
    from src.pipeline_runner import REGISTRY  # noqa: PLC0415

    assert "self_rag_inspired" in REGISTRY


def test_docstring_mentions_prompt_based_limitation() -> None:
    """El docstring del módulo debe declarar explícitamente la limitación."""
    doc = self_rag_mod.__doc__ or ""
    assert "prompt-based" in doc.lower() or "prompt" in doc.lower()
    assert "reflection" in doc.lower()
    # Y debe referenciar el ADR.
    assert "docs/decisions" in doc or "ADR" in doc or "0002" in doc
