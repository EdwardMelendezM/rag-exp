"""Evaluación RAGAS (faithfulness, context_recall, answer_relevancy).

Scaffold mínimo: extrae (question, contexts, answer, ground_truth) de los
`raw_llm_calls` guardados en cada Prediction, y deja la puerta abierta para
invocar `ragas.evaluate(...)` cuando el usuario quiera correrlo.

RAGAS es opcional (extra `[eval]`); si no está instalado, las funciones
degradan gracefully con un warning.
"""

from __future__ import annotations

from typing import Any


def _safe_import_ragas() -> dict[str, Any]:
    try:
        from ragas import evaluate  # noqa: PLC0415
        from ragas.metrics import (  # noqa: PLC0415
            answer_relevancy,
            context_recall,
            faithfulness,
        )

        return {
            "evaluate": evaluate,
            "faithfulness": faithfulness,
            "context_recall": context_recall,
            "answer_relevancy": answer_relevancy,
        }
    except ImportError as exc:
        raise ImportError("ragas no está instalado. Instala con: pip install -e '.[eval]'") from exc


def extract_ragas_samples(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convierte cada Prediction a un sample {question, contexts, answer, ground_truth}.

    Usa el primer raw_llm_call con prompt_name == 'classify' para la answer.
    Los contexts se extraen de metadata.context_docs (si existe).
    """
    samples: list[dict[str, Any]] = []
    for p in predictions:
        metadata = p.get("metadata") or {}
        context_docs = metadata.get("context_docs", []) or []
        answer = ""
        for call in p.get("raw_llm_calls") or []:
            if call.get("prompt_name") == "classify":
                answer = str(call.get("response", ""))
                break
        samples.append(
            {
                "question": str(p.get("rationale", "")) or "(no rationale)",
                "contexts": [str(c) for c in context_docs],
                "answer": answer,
                "ground_truth": (
                    f"PHQ-8 binary label = {p.get('ground_truth')}; "
                    f"predicted = {p.get('phq8_binary_pred')}"
                ),
            }
        )
    return samples


def run_ragas(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Corre RAGAS. Devuelve métricas o {} si ragas no está disponible."""
    try:
        ragas_mods = _safe_import_ragas()
    except ImportError:
        return {}
    samples = extract_ragas_samples(predictions)
    # El usuario debe tener ragas.dataset.Dataset configurado con su schema.
    # Devolvemos el placeholder para que el llamador sepa qué hacer.
    return {
        "n_samples": len(samples),
        "metrics_available": ["faithfulness", "context_recall", "answer_relevancy"],
        "hint": "Carga samples en un ragas.dataset.EvaluationDataset y llama ragas.evaluate().",
        "imports_ok": list(ragas_mods.keys()),
    }
