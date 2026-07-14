"""Señales de explicabilidad cuantificables para los resultados del pipeline.

Estas señales alimentan el análisis cualitativo del manuscrito y permiten
comparar la "calidad explicativa" entre arquitecturas más allá de la métrica
agregada (F1, sens, spec).
"""

from __future__ import annotations

import re
from typing import Any

_CRITERION_PATTERNS = [
    r"\bDSM-5\s+[A-C][1-9]\b",
    r"\bPHQ-?8\b",
    r"\bPHQ-?9\b",
    r"\bMDD\b",
    r"\bMajor\s+Depressive\s+Disorder\b",
]
_STEPWISE_INDICATORS = [
    r"\bfirstly\b",
    r"\bfirst\b",
    r"\bsecondly\b",
    r"\bsecond\b",
    r"\bthen\b",
    r"\bfinally\b",
    r"\bbecause\b",
    r"\btherefore\b",
    r"\bstep\s+\d+\b",
    r"\d\.\s",  # "1. ", "2. "
]


def count_evidence_quotes(rationale: str, evidence_quotes: list[str] | None = None) -> int:
    """Cuenta citas explícitas: evidence_quotes (si se pasa) + comillas en rationale.

    Una cita es un fragmento entre comillas. evidence_quotes tiene prioridad
    porque es la lista explícita que devolvió el modelo.
    """
    if evidence_quotes is not None:
        return len([q for q in evidence_quotes if q.strip()])
    return len(re.findall(r'"([^"]+)"', rationale))


def count_criteria_citations(rationale: str) -> int:
    """Cuenta menciones explícitas a criterios DSM-5 / PHQ-8 / MDD."""
    total = 0
    for pat in _CRITERION_PATTERNS:
        total += len(re.findall(pat, rationale, flags=re.IGNORECASE))
    return total


def has_stepwise_reasoning(rationale: str) -> bool:
    """True si el rationale muestra razonamiento paso-a-paso (al menos 2 marcadores)."""
    indicators = sum(
        len(re.findall(pat, rationale, flags=re.IGNORECASE)) for pat in _STEPWISE_INDICATORS
    )
    return indicators >= 2


def compute_signals(prediction: dict[str, Any]) -> dict[str, Any]:
    """Devuelve todas las señales para una Prediction (dict ya serializado)."""
    rationale = prediction.get("rationale", "")
    return {
        "n_evidence_quotes": count_evidence_quotes(rationale, prediction.get("evidence_quotes")),
        "n_criteria_citations": count_criteria_citations(rationale),
        "has_stepwise_reasoning": has_stepwise_reasoning(rationale),
        "rationale_length": len(rationale),
    }


def aggregate_signals(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Promedia las señales sobre una lista de predicciones."""
    if not predictions:
        return {
            "mean_evidence_quotes": 0.0,
            "mean_criteria_citations": 0.0,
            "frac_stepwise": 0.0,
            "mean_rationale_length": 0.0,
            "n_predictions": 0,
        }
    signals = [compute_signals(p) for p in predictions]
    n = len(signals)
    return {
        "mean_evidence_quotes": sum(s["n_evidence_quotes"] for s in signals) / n,
        "mean_criteria_citations": sum(s["n_criteria_citations"] for s in signals) / n,
        "frac_stepwise": sum(1 for s in signals if s["has_stepwise_reasoning"]) / n,
        "mean_rationale_length": sum(s["rationale_length"] for s in signals) / n,
        "n_predictions": n,
    }
