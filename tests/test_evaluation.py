"""Tests del harness de evaluación: quantitative + explainability + manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evaluation.build_manifest import build_manifest
from evaluation.explainability_signals import (
    aggregate_signals,
    compute_signals,
    count_criteria_citations,
    count_evidence_quotes,
    has_stepwise_reasoning,
)
from evaluation.quantitative import (
    bootstrap_ci,
    compute_metrics,
    mcnemar_test,
    metric_macro_f1,
)

# --- Quantitative ------------------------------------------------------


def test_compute_metrics_perfect_classifier() -> None:
    results = [
        {"participant_id": 1, "phq8_binary_pred": 0, "ground_truth": 0},
        {"participant_id": 2, "phq8_binary_pred": 1, "ground_truth": 1},
        {"participant_id": 3, "phq8_binary_pred": 0, "ground_truth": 0},
        {"participant_id": 4, "phq8_binary_pred": 1, "ground_truth": 1},
    ]
    m = compute_metrics(results)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["sensitivity"] == pytest.approx(1.0)
    assert m["specificity"] == pytest.approx(1.0)
    assert m["n_sessions"] == 4


def test_compute_metrics_all_wrong() -> None:
    results = [
        {"participant_id": 1, "phq8_binary_pred": 1, "ground_truth": 0},
        {"participant_id": 2, "phq8_binary_pred": 0, "ground_truth": 1},
    ]
    m = compute_metrics(results)
    assert m["macro_f1"] == pytest.approx(0.0)
    assert m["sensitivity"] == 0.0
    assert m["specificity"] == 0.0


def test_compute_metrics_empty() -> None:
    m = compute_metrics([])
    assert m["n_sessions"] == 0
    assert m["macro_f1"] == 0.0


def test_mcnemar_same_predictions_zero_discordance() -> None:
    """Si ambas arquitecturas predicen idéntico, el p-value debe ser ~1.0."""
    a = [
        {"participant_id": 1, "phq8_binary_pred": 0, "ground_truth": 0},
        {"participant_id": 2, "phq8_binary_pred": 1, "ground_truth": 1},
        {"participant_id": 3, "phq8_binary_pred": 1, "ground_truth": 0},  # discordante
        {"participant_id": 4, "phq8_binary_pred": 0, "ground_truth": 0},
    ]
    b = list(a)  # idéntica
    result = mcnemar_test(a, b)
    assert result["statistic"] == 0.0
    assert result["p_value"] == pytest.approx(1.0)


def test_mcnemar_different_predictions_significant() -> None:
    """Si arquitecturas discrepan mucho, McNemar debe detectarlo."""
    a = [
        {"participant_id": 1, "phq8_binary_pred": 0, "ground_truth": 0},
        {"participant_id": 2, "phq8_binary_pred": 1, "ground_truth": 1},
        {"participant_id": 3, "phq8_binary_pred": 1, "ground_truth": 0},
        {"participant_id": 4, "phq8_binary_pred": 0, "ground_truth": 0},
    ]
    b = [
        {"participant_id": 1, "phq8_binary_pred": 0, "ground_truth": 0},
        {"participant_id": 2, "phq8_binary_pred": 1, "ground_truth": 1},
        {"participant_id": 3, "phq8_binary_pred": 0, "ground_truth": 0},  # FLIP
        {"participant_id": 4, "phq8_binary_pred": 0, "ground_truth": 0},
    ]
    result = mcnemar_test(a, b)
    # Con solo 1 discordancia sobre 4 casos, p exacto = 1.0 (binomial(1, 0.5)).
    assert result["p_value"] == pytest.approx(1.0)


def test_mcnemar_requires_same_ground_truth() -> None:
    a = [{"participant_id": 1, "phq8_binary_pred": 0, "ground_truth": 0}]
    b = [{"participant_id": 1, "phq8_binary_pred": 0, "ground_truth": 1}]
    with pytest.raises(ValueError, match="ground_truth"):
        mcnemar_test(a, b)


def test_bootstrap_ci_returns_interval() -> None:
    """bootstrap_ci devuelve IC que contiene el valor verdadero con alta probabilidad."""
    results = [
        {"participant_id": i, "phq8_binary_pred": i % 2, "ground_truth": i % 2} for i in range(40)
    ]
    ci = bootstrap_ci(results, metric_macro_f1, n_boot=500, seed=42)
    assert ci["mean"] == pytest.approx(1.0, abs=0.01)
    assert ci["low"] == pytest.approx(1.0, abs=0.01)
    assert ci["high"] == pytest.approx(1.0, abs=0.01)
    assert ci["n_boot"] == 500


def test_bootstrap_ci_empty() -> None:
    ci = bootstrap_ci([], metric_macro_f1)
    assert ci["n_boot"] == 0


# --- Explainability -----------------------------------------------------


def test_count_evidence_quotes_explicit_list() -> None:
    assert count_evidence_quotes("anything", ["a", "b", "c"]) == 3
    assert count_evidence_quotes("anything", ["a", "", "c"]) == 2


def test_count_evidence_quotes_from_rationale() -> None:
    rationale = 'He cited "anhedonia" and "fatigue" as key signals.'
    assert count_evidence_quotes(rationale) == 2


def test_count_criteria_citations_dsm5() -> None:
    rationale = "Meets DSM-5 A1 and DSM-5 A2 criteria. PHQ-8 score high."
    assert count_criteria_citations(rationale) >= 3


def test_count_criteria_citations_zero() -> None:
    assert count_criteria_citations("just a plain rationale") == 0


def test_has_stepwise_reasoning_true() -> None:
    rationale = "First, the patient reports low mood. Then, fatigue. Finally, weight loss."
    assert has_stepwise_reasoning(rationale) is True


def test_has_stepwise_reasoning_false() -> None:
    assert has_stepwise_reasoning("brief rationale") is False


def test_compute_signals_full_prediction() -> None:
    pred = {
        "rationale": 'First, "anhedonia" is present. Then DSM-5 A1.',
        "evidence_quotes": ["anhedonia"],
    }
    s = compute_signals(pred)
    assert s["n_evidence_quotes"] == 1
    assert s["n_criteria_citations"] == 1
    assert s["has_stepwise_reasoning"] is True
    assert s["rationale_length"] == len(pred["rationale"])


def test_aggregate_signals_empty() -> None:
    agg = aggregate_signals([])
    assert agg["n_predictions"] == 0


def test_aggregate_signals_averages_correctly() -> None:
    preds = [
        {"rationale": '"a" and "b" — DSM-5 A1.', "evidence_quotes": ["a", "b"]},
        {"rationale": "short", "evidence_quotes": []},
    ]
    agg = aggregate_signals(preds)
    assert agg["n_predictions"] == 2
    # (2 + 0) / 2 = 1.0 evidence quote de media.
    assert agg["mean_evidence_quotes"] == 1.0
    assert agg["mean_criteria_citations"] == 0.5


# --- Manifest -----------------------------------------------------------


def test_build_manifest_writes_json(tmp_path: Path) -> None:
    """build_manifest agrega todos los .json de results/ en un manifest.json."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    # Dos archivos de ejemplo.
    (results_dir / "arch_a_T_fold0.json").write_text(
        json.dumps(
            [
                {
                    "participant_id": 1,
                    "phq8_binary_pred": 1,
                    "ground_truth": 1,
                    "rationale": 'First, "anhedonia" — DSM-5 A1.',
                    "evidence_quotes": ["anhedonia"],
                    "cost_usd": 0.001,
                    "safety": {"action": "proceed"},
                },
                {
                    "participant_id": 2,
                    "phq8_binary_pred": 0,
                    "ground_truth": 0,
                    "rationale": "ok",
                    "evidence_quotes": [],
                    "cost_usd": 0.001,
                    "safety": {"action": "proceed"},
                },
            ]
        ),
        encoding="utf-8",
    )
    (results_dir / "arch_b_T_fold0.json").write_text(
        json.dumps(
            [
                {
                    "participant_id": 1,
                    "phq8_binary_pred": 1,
                    "ground_truth": 1,
                    "rationale": "long rationale with no quotes",
                    "evidence_quotes": [],
                    "cost_usd": 0.002,
                    "safety": {"action": "human_review"},
                }
            ]
        ),
        encoding="utf-8",
    )
    manifest = build_manifest(results_dir=results_dir)
    assert manifest["n_files"] == 2
    assert "generated_at" in manifest
    summaries = manifest["summaries"]
    assert len(summaries) == 2
    # arch_a tiene macro_f1 = 1.0
    a = next(s for s in summaries if s["file"] == "arch_a_T_fold0.json")
    assert a["metrics"]["macro_f1"] == pytest.approx(1.0)
    assert a["n_safety_flagged"] == 0
    b = next(s for s in summaries if s["file"] == "arch_b_T_fold0.json")
    assert b["n_safety_flagged"] == 1
    assert b["total_cost_usd"] == pytest.approx(0.002)


def test_build_manifest_empty_dir(tmp_path: Path) -> None:
    results_dir = tmp_path / "empty"
    results_dir.mkdir()
    manifest = build_manifest(results_dir=results_dir)
    assert manifest["n_files"] == 0
    assert manifest["summaries"] == []


def test_build_manifest_persists_file(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "x.json").write_text(
        json.dumps([{"participant_id": 1, "phq8_binary_pred": 1, "ground_truth": 1}]),
        encoding="utf-8",
    )
    out = tmp_path / "manifest.json"
    build_manifest(results_dir=results_dir, out_path=out)
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["n_files"] == 1
