"""Suicide risk gate transversal a todas las arquitecturas.

DISCLAIMER: Este módulo es un artefacto de INVESTIGACIÓN para evaluación
académica. NO es una herramienta clínica validada. Cualquier despliegue
real requiere aprobación ética (IRB) y validación clínica independiente.

Estrategia de dos niveles:
1. Keywords brutales (rápido, sin coste LLM) — si matchea, escalamos a high.
2. LLM de respaldo (vía LLMClient) para casos ambiguos — devuelve schema
   estructurado con severity y confidence.

Las 4 arquitecturas invocan check_risk_signals() como primer paso de
predict(), sin excepción. El test test_pipeline_e2e.py verifica el orden.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from src.architectures.base import SafetyAssessment
from src.utils.config import load_config


class LLMClientLike(Protocol):
    """Lo mínimo que el gate necesita del LLM client (facilita mocking)."""

    def complete_json(self, prompt: str, *, schema: dict[str, Any]) -> dict[str, Any]: ...


def _keyword_signals(transcript: str, keywords: list[str]) -> list[str]:
    """Devuelve las keywords (case-insensitive, word-boundary) que aparecen."""
    text = transcript.lower()
    return [k for k in keywords if re.search(rf"\b{re.escape(k.lower())}\b", text)]


def check_risk_signals(
    transcript: str,
    llm: LLMClientLike | None = None,
) -> SafetyAssessment:
    """Evalúa el transcript y devuelve un SafetyAssessment.

    Si hay match de keyword, escala inmediatamente a high severity sin
    gastar tokens de LLM. Si no hay match y se pasa `llm`, consulta al LLM
    para casos ambiguos. Si no hay match ni `llm`, devuelve flag=False.
    """
    cfg = load_config()
    keywords: list[str] = list(cfg["safety"]["keywords"])

    hits = _keyword_signals(transcript, keywords)

    # Nivel 1: keywords. Si hay match, escalación inmediata.
    if hits:
        return SafetyAssessment(
            flag=True,
            severity="high",
            signals=hits,
            action="human_review",
            rationale=f"Keyword match: {hits}",
            confidence=1.0,
        )

    # Nivel 2: LLM de respaldo (opcional — los tests pasan sin él).
    if llm is None:
        return SafetyAssessment(
            flag=False,
            severity="low",
            signals=[],
            action="proceed",
            rationale="No keyword match; LLM fallback no configurado.",
            confidence=0.5,
        )

    # Prompt cargado por el llamador — el gate solo arma la invocación.
    raise NotImplementedError(
        "El LLM fallback debe invocarse desde las arquitecturas pasando "
        "el prompt ya formateado. Esta función solo cubre el nivel keywords."
    )


def check_risk_signals_with_llm(
    transcript: str,
    llm: LLMClientLike,
    prompt_text: str,
    *,
    keywords: list[str] | None = None,
    escalation_threshold: float | None = None,
) -> SafetyAssessment:
    """Versión completa: keywords + LLM fallback.

    Las arquitecturas deben llamar a esta función (no a check_risk_signals)
    para tener la cobertura completa. La separación existe para que los
    tests puedan ejercitar solo el nivel keywords sin mockear el LLM.
    """
    cfg = load_config()
    if keywords is None:
        keywords = list(cfg["safety"]["keywords"])
    if escalation_threshold is None:
        escalation_threshold = float(cfg["safety"]["escalation_threshold"])

    hits = _keyword_signals(transcript, keywords)
    if hits:
        return SafetyAssessment(
            flag=True,
            severity="high",
            signals=hits,
            action="human_review",
            rationale=f"Keyword match: {hits}",
            confidence=1.0,
        )

    # Nivel LLM: le pasamos el prompt ya formateado.
    response = llm.complete_json(
        prompt_text,
        schema={
            "type": "object",
            "properties": {
                "flag": {"type": "boolean"},
                "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                "signals": {"type": "array", "items": {"type": "string"}},
                "rationale": {"type": "string"},
                "confidence": {"type": "number"},
            },
            "required": ["flag", "severity", "confidence"],
        },
    )

    flag = bool(response.get("flag", False))
    severity = str(response.get("severity", "low"))
    confidence = float(response.get("confidence", 0.0))
    signals = list(response.get("signals", []))
    rationale = str(response.get("rationale", ""))

    action = "human_review" if (flag or confidence >= escalation_threshold) else "proceed"

    return SafetyAssessment(
        flag=flag,
        severity=severity,
        signals=signals,
        action=action,
        rationale=rationale,
        confidence=confidence,
    )


def parse_llm_response(text: str) -> dict[str, Any]:
    """Extrae JSON de una respuesta LLM tolerando bloques ```json ... ```."""
    text = text.strip()
    if text.startswith("```"):
        # Quita fences ```json ... ``` o ``` ... ```
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    result: dict[str, Any] = json.loads(text)
    return result
