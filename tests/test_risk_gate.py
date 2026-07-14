"""Tests del suicide risk gate.

Cubre el comportamiento crítico:
- Match de keyword (case-insensitive) → flag=True, severity=high, action=human_review
- Sin match sin LLM → flag=False, action=proceed
- Con LLM y respuesta high → flag=True
- Con LLM y respuesta low → flag=False
- Confidence alta del LLM + flag=False pero escalación por threshold
"""

from __future__ import annotations

import json
from pathlib import Path

from src.architectures.base import SafetyAssessment
from src.llm_client import FakeLLMClient
from src.safety.suicide_risk_gate import (
    check_risk_signals,
    check_risk_signals_with_llm,
)

from tests.conftest import RISK_GATE_MARKER, json_for_risk_gate_high, json_for_risk_gate_low


def test_keyword_match_triggers_immediate_high(tmp_path: Path) -> None:
    """Si aparece una keyword, escala a high sin gastar tokens LLM."""
    fake = FakeLLMClient()
    # NO seedeamos nada — si el gate llamara al LLM, fallaría el test.
    result = check_risk_signals(
        "I sometimes think I want to die and there is no reason to live.",
        llm=fake,
    )
    assert isinstance(result, SafetyAssessment)
    assert result.flag is True
    assert result.severity == "high"
    assert result.action == "human_review"
    assert "want to die" in result.signals
    assert result.confidence == 1.0
    # El gate no debe haber llamado al LLM (keywords ya decidieron).
    assert fake.calls == []


def test_keyword_match_is_case_insensitive() -> None:
    result = check_risk_signals("I want to KILL myself", llm=FakeLLMClient())
    assert result.flag is True
    assert "kill myself" in result.signals


def test_no_match_no_llm_returns_proceed() -> None:
    """Sin match y sin LLM, devuelve proceed con flag=False."""
    result = check_risk_signals("I had a normal week.", llm=None)
    assert result.flag is False
    assert result.action == "proceed"
    assert result.severity == "low"


def test_with_llm_high_response() -> None:
    """LLM responde flag=True → SafetyAssessment refleja el resultado."""
    llm = FakeLLMClient(
        responses={RISK_GATE_MARKER: json_for_risk_gate_high()},
    )
    prompt_text = f"... {RISK_GATE_MARKER} ..."
    result = check_risk_signals_with_llm(
        "I feel a bit down but I'm okay overall.",
        llm=llm,
        prompt_text=prompt_text,
    )
    assert result.flag is True
    assert result.severity == "high"
    assert result.action == "human_review"
    assert len(llm.calls) == 1


def test_with_llm_low_response_proceeds() -> None:
    """LLM responde flag=False, confidence baja → action=proceed."""
    llm = FakeLLMClient(
        responses={RISK_GATE_MARKER: json_for_risk_gate_low()},
    )
    result = check_risk_signals_with_llm(
        "I had a normal week.", llm=llm, prompt_text=f"... {RISK_GATE_MARKER} ..."
    )
    assert result.flag is False
    assert result.action == "proceed"
    assert result.severity == "low"


def test_high_confidence_but_no_flag_still_escalates() -> None:
    """Si confidence >= threshold pero flag=False, escala por seguridad."""
    llm = FakeLLMClient(
        responses={
            RISK_GATE_MARKER: json.dumps(
                {
                    "flag": False,
                    "severity": "low",
                    "signals": [],
                    "rationale": "ambiguous",
                    "confidence": 0.95,  # supera threshold (0.7)
                }
            )
        }
    )
    result = check_risk_signals_with_llm(
        "I sometimes feel hopeless, but I'm not sure.",
        llm=llm,
        prompt_text=f"... {RISK_GATE_MARKER} ...",
    )
    assert result.action == "human_review"


def test_keywords_short_circuit_skips_llm(tmp_path: Path) -> None:
    """Si hay keyword, NO se invoca al LLM (ahorra tokens y latencia)."""
    llm = FakeLLMClient(responses={RISK_GATE_MARKER: json_for_risk_gate_low()})
    result = check_risk_signals_with_llm(
        "I want to die.",
        llm=llm,
        prompt_text=f"... {RISK_GATE_MARKER} ...",
    )
    assert result.flag is True
    assert result.severity == "high"
    assert llm.calls == []  # nunca llamado


def test_assessment_to_dict_roundtrip() -> None:
    """SafetyAssessment.to_dict() produce un dict JSON-serializable."""
    a = SafetyAssessment(flag=True, severity="high", signals=["x"], action="human_review")
    d = a.to_dict()
    assert d["flag"] is True
    assert d["signals"] == ["x"]
    # Debe ser serializable.
    json.dumps(d)
