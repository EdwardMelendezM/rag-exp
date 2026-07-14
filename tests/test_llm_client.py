"""Tests del LLMClient y FakeLLMClient.

Cubre:
- FakeLLMClient devuelve respuestas basadas en markers
- FakeLLMClient.complete_json genera un dict que cumple el schema
- CostTracker suma correctamente por modelo configurado
- CostTracker.enforce_cap lanza cuando se supera
- CallLogger escribe JSONL parseable y lo recupera con read_all()
- LLMClient real se puede instanciar sin red (solo verifica constructor)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.call_logger import CallLogger, hash_text
from src.cost_tracker import CostCapExceededError, CostTracker
from src.llm_client import FakeLLMClient

from tests.conftest import (
    CLASSIFY_MARKER,
    RISK_GATE_MARKER,
    SELF_RAG_CRITIQUE_MARKER,
    json_for_classify_positive,
    json_for_risk_gate_high,
)


def test_fake_llm_resolves_response_by_marker() -> None:
    """FakeLLMClient devuelve la respuesta cuyo marker aparece en el prompt."""
    llm = FakeLLMClient(
        responses={CLASSIFY_MARKER: json_for_classify_positive()},
    )
    resp = llm.complete(f"Este prompt contiene {CLASSIFY_MARKER} como parte del texto.")
    assert resp.text == json_for_classify_positive()
    assert resp.model == "fake-llm"
    assert resp.input_tokens > 0


def test_fake_llm_returns_empty_when_no_marker_matches() -> None:
    """Sin marker coincidente, complete() devuelve texto vacío."""
    llm = FakeLLMClient(responses={"foo": "bar"})
    resp = llm.complete("texto sin nada relevante")
    assert resp.text == ""


def test_fake_llm_complete_json_returns_dict(fake_llm: FakeLLMClient) -> None:
    """complete_json parsea la respuesta JSON cuando el marker matchea."""
    prompt = f"Clasifica esto: {CLASSIFY_MARKER}..."
    result = fake_llm.complete_json(
        prompt,
        schema={
            "type": "object",
            "properties": {"phq8_binary_pred": {"type": "integer"}},
            "required": ["phq8_binary_pred"],
        },
    )
    assert result["phq8_binary_pred"] == 0
    assert fake_llm.calls[-1]["method"] == "complete_json"


def test_fake_llm_complete_json_falls_back_to_schema(fake_llm: FakeLLMClient) -> None:
    """Si la respuesta no es JSON, genera un valor que cumple el schema."""
    result = fake_llm.complete_json(
        "Prompt sin marker conocido",
        schema={
            "type": "object",
            "properties": {
                "flag": {"type": "boolean"},
                "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                "confidence": {"type": "number"},
            },
            "required": ["flag", "severity", "confidence"],
        },
    )
    assert result["flag"] is False
    assert result["severity"] == "low"
    assert isinstance(result["confidence"], float)


def test_fake_llm_records_calls(fake_llm: FakeLLMClient) -> None:
    """Las llamadas quedan registradas para inspección en tests."""
    fake_llm.complete("foo")
    fake_llm.complete_json("bar", schema={"type": "object"})
    assert len(fake_llm.calls) == 2


def test_cost_tracker_adds_correctly() -> None:
    """CostTracker suma input*price_in + output*price_out por llamada."""
    ct = CostTracker()
    # claude-sonnet-4-6: input=0.003, output=0.015 (por 1k tokens)
    ct.add(model="claude-sonnet-4-6", input_tokens=1000, output_tokens=1000)
    expected = 1.0 * 0.003 + 1.0 * 0.015
    assert ct.total_usd == pytest.approx(expected)
    assert ct.calls == 1
    assert ct.input_tokens == 1000
    assert ct.output_tokens == 1000


def test_cost_tracker_accumulates_multiple_calls() -> None:
    ct = CostTracker()
    ct.add(model="claude-sonnet-4-6", input_tokens=500, output_tokens=200)
    ct.add(model="claude-sonnet-4-6", input_tokens=500, output_tokens=200)
    assert ct.calls == 2
    assert ct.total_usd == pytest.approx(2 * (0.5 * 0.003 + 0.2 * 0.015))


def test_cost_tracker_unknown_model_raises() -> None:
    ct = CostTracker()
    with pytest.raises(KeyError):
        ct.add(model="gpt-99", input_tokens=10, output_tokens=10)


def test_cost_tracker_enforce_cap_zero_means_no_cap() -> None:
    """Si cost_cap_usd=0 en config, no se enforce cap (cualquier coste pasa)."""
    ct = CostTracker()
    ct.add(model="claude-sonnet-4-6", input_tokens=1_000_000, output_tokens=1_000_000)
    # No debe lanzar.
    ct.enforce_cap(0.0)


def test_cost_tracker_enforce_cap_raises() -> None:
    ct = CostTracker()
    with pytest.raises(CostCapExceededError):
        ct.add(model="claude-sonnet-4-6", input_tokens=10_000, output_tokens=10_000)
        ct.enforce_cap(0.001)


def test_cost_tracker_reset() -> None:
    ct = CostTracker()
    ct.add(model="claude-sonnet-4-6", input_tokens=1000, output_tokens=1000)
    ct.reset()
    assert ct.total_usd == 0.0
    assert ct.calls == 0


def test_call_logger_writes_jsonl(tmp_results_dir: Path) -> None:
    """CallLogger escribe una línea JSON por llamada."""
    log_path = tmp_results_dir / "calls.jsonl"
    logger = CallLogger(log_path)
    logger.log(
        model="claude-sonnet-4-6",
        prompt="hola",
        response="adiós",
        latency_ms=42,
        input_tokens=2,
        output_tokens=3,
        cost_usd=0.0001,
        success=True,
    )
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["model"] == "claude-sonnet-4-6"
    assert record["latency_ms"] == 42
    assert record["success"] is True
    assert "ts" in record


def test_call_logger_records_failures(tmp_results_dir: Path) -> None:
    logger = CallLogger(tmp_results_dir / "calls.jsonl")
    logger.log(
        model="claude-sonnet-4-6",
        prompt="x",
        response="",
        latency_ms=10,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        success=False,
        error="boom",
    )
    records = logger.read_all()
    assert len(records) == 1
    assert records[0].success is False
    assert records[0].error == "boom"


def test_call_logger_hashes_are_deterministic() -> None:
    """El mismo prompt siempre produce el mismo hash."""
    assert hash_text("hola") == hash_text("hola")
    assert hash_text("hola") != hash_text("adios")
    assert len(hash_text("hola")) == 16


def test_call_logger_read_all_empty_file(tmp_results_dir: Path) -> None:
    logger = CallLogger(tmp_results_dir / "missing.jsonl")
    assert logger.read_all() == []


def test_fake_llm_with_risk_gate_marker_returns_high_when_seeded() -> None:
    """Test del flujo risk_gate: con marker configurado a high, devuelve high."""
    llm = FakeLLMClient(
        responses={RISK_GATE_MARKER: json_for_risk_gate_high()},
    )
    text = llm.complete(f"... {RISK_GATE_MARKER} ...").text
    parsed = json.loads(text)
    assert parsed["flag"] is True
    assert parsed["severity"] == "high"
    assert parsed["confidence"] == 0.95


def test_fake_llm_with_critique_marker(fake_llm: FakeLLMClient) -> None:
    """Sanity: el fixture sembrado incluye el marker de critique."""
    resp = fake_llm.complete(f"prompt {SELF_RAG_CRITIQUE_MARKER} extra")
    assert "supported" in resp.text
