"""Métricas cuantitativas para comparar arquitecturas sobre las mismas sesiones.

Funciones:
- compute_metrics(results)  → macro-F1, F1 por clase, sens, spec, accuracy
- mcnemar_test(a, b)        → estadístico y p-valor (comparación pareada)
- bootstrap_ci(results, fn) → IC 95% por bootstrap para una métrica cualquiera

Las funciones esperan `results` como lista de dicts con al menos:
  {"participant_id", "phq8_binary_pred", "ground_truth"}
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from statsmodels.stats.contingency_tables import mcnemar


def _y_true_y_pred(results: list[dict]) -> tuple[list[int], list[int]]:
    """Extrae y_true / y_pred de la lista de resultados."""
    y_true = [int(r["ground_truth"]) for r in results]
    y_pred = [int(r["phq8_binary_pred"]) for r in results]
    return y_true, y_pred


def compute_metrics(results: list[dict]) -> dict[str, float]:
    """Devuelve macro-F1, F1 por clase, sensibilidad, especificidad, accuracy.

    Sensibilidad = recall de la clase positiva (1).
    Especificidad = recall de la clase negativa (0).
    """
    if not results:
        return {
            "macro_f1": 0.0,
            "f1_class_0": 0.0,
            "f1_class_1": 0.0,
            "sensitivity": 0.0,
            "specificity": 0.0,
            "accuracy": 0.0,
            "n_sessions": 0,
        }
    y_true, y_pred = _y_true_y_pred(results)
    _prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_class_0": float(f1[0]),
        "f1_class_1": float(f1[1]),
        "sensitivity": float(rec[1]),  # recall clase 1
        "specificity": float(rec[0]),  # recall clase 0
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_sessions": len(results),
    }


def mcnemar_test(results_a: list[dict], results_b: list[dict]) -> dict[str, float]:
    """Test de McNemar para comparación pareada entre dos arquitecturas.

    Devuelve {statistic, p_value}. Asume que ambas listas cubren los MISMOS
    participant_ids en el MISMO orden.
    """
    ya, pa = _y_true_y_pred(results_a)
    yb, pb = _y_true_y_pred(results_b)
    if ya != yb:
        raise ValueError("Las dos listas deben tener los mismos ground_truth")
    # Tabla de contingencia: [[ambas_correcta, a_ok_b_no], [a_no_b_ok, ambas_no]]
    correct_a = [int(pa[i] == ya[i]) for i in range(len(ya))]
    correct_b = [int(pb[i] == yb[i]) for i in range(len(yb))]
    both = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if a == 1 and b == 1)
    a_only = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if a == 1 and b == 0)
    b_only = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if a == 0 and b == 1)
    neither = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if a == 0 and b == 0)
    table = [[both, a_only], [b_only, neither]]
    # exact=True para muestras pequeñas (más conservador).
    result = mcnemar(table, exact=True)
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def bootstrap_ci(
    results: list[dict],
    metric_fn: Callable[[list[dict]], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """IC bootstrap (1-alpha) para cualquier métrica derivada de results.

    Devuelve {mean, low, high}.
    """
    if not results:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "n_boot": 0}
    rng = np.random.default_rng(seed)
    n = len(results)
    samples: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot = [results[i] for i in idx]
        samples.append(metric_fn(boot))
    samples_arr = np.array(samples)
    low_q = 100 * (alpha / 2)
    high_q = 100 * (1 - alpha / 2)
    return {
        "mean": float(samples_arr.mean()),
        "low": float(np.percentile(samples_arr, low_q)),
        "high": float(np.percentile(samples_arr, high_q)),
        "n_boot": n_boot,
    }


def metric_macro_f1(results: list[dict]) -> float:
    """Helper: extrae macro_f1 de un subconjunto bootstrap."""
    return compute_metrics(results)["macro_f1"]
