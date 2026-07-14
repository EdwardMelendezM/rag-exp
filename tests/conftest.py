"""Fixtures compartidas entre tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.llm_client import FakeLLMClient

# Marcadores únicos por prompt — los tests usan estos para distinguir.
RISK_GATE_MARKER = "suicidal ideation"
CLASSIFY_MARKER = "shows symptoms consistent with"
SELF_RAG_RETRIEVE_MARKER = "need to retrieve"
SELF_RAG_RELEVANCE_MARKER = "retrieved passage relevant"
SELF_RAG_CRITIQUE_MARKER = "Critique the following"


def json_for_risk_gate_high() -> str:
    return (
        '{"flag": true, "severity": "high", "signals": ["ideation"], '
        '"rationale": "test", "confidence": 0.95}'
    )


def json_for_risk_gate_low() -> str:
    return (
        '{"flag": false, "severity": "low", "signals": [], "rationale": "test", "confidence": 0.1}'
    )


def json_for_classify_negative() -> str:
    return (
        '{"phq8_binary_pred": 0, "rationale": "no symptoms", '
        '"evidence_quotes": ["feeling okay"], "criteria_cited": [], "confidence": 0.6}'
    )


def json_for_classify_positive() -> str:
    return (
        '{"phq8_binary_pred": 1, "rationale": "multiple symptoms", '
        '"evidence_quotes": ["exhausted every morning"], '
        '"criteria_cited": ["DSM-5 A1"], "confidence": 0.85}'
    )


def json_for_critique_supported() -> str:
    return '{"supported": true, "issues": [], "revised_confidence": 0.8}'


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    """LLM client falso con respuestas sembradas para los prompts más comunes."""
    return FakeLLMClient(
        responses={
            RISK_GATE_MARKER: json_for_risk_gate_low(),
            CLASSIFY_MARKER: json_for_classify_negative(),
            SELF_RAG_RETRIEVE_MARKER: "yes",
            SELF_RAG_RELEVANCE_MARKER: "relevant",
            SELF_RAG_CRITIQUE_MARKER: json_for_critique_supported(),
        }
    )


@pytest.fixture
def tmp_results_dir(tmp_path: Path) -> Path:
    """Directorio temporal para resultados (logs JSONL, manifest)."""
    d = tmp_path / "results"
    d.mkdir()
    return d
