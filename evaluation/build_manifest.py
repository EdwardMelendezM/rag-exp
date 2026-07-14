"""Construye results/manifest.json agregando métricas de todos los JSON.

Recorre results/raw/*.json (o cualquier directorio) y para cada archivo
calcula:
- métricas cuantitativas (macro-F1, sens, spec, accuracy)
- señales de explicabilidad (citas, criterios, stepwise)
- coste total y nº de llamadas al LLM

El manifest es el input para las tablas comparativas de la tesis.

Uso:
    python -m evaluation.build_manifest
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.config import load_config

from evaluation.explainability_signals import aggregate_signals
from evaluation.quantitative import compute_metrics


def _gather_results_files(results_dir: Path) -> list[Path]:
    """Devuelve todos los .json en results_dir que parezcan outputs del runner.

    Excluye safety/, manifest.json y archivos en subdirs (results/raw/...).
    """
    return sorted(p for p in results_dir.glob("*.json") if p.name != "manifest.json")


def _summarize_one(path: Path) -> dict[str, Any]:
    """Lee un archivo de resultados y devuelve métricas agregadas."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        return {"file": path.name, "error": "not a list"}
    metrics = compute_metrics(data)
    signals = aggregate_signals(data)
    cost = sum(float(r.get("cost_usd", 0.0)) for r in data)
    return {
        "file": path.name,
        "n_predictions": len(data),
        "metrics": metrics,
        "explainability": signals,
        "total_cost_usd": cost,
        "n_safety_flagged": sum(
            1 for r in data if (r.get("safety") or {}).get("action") == "human_review"
        ),
    }


def build_manifest(results_dir: Path | None = None, out_path: Path | None = None) -> dict[str, Any]:
    """Construye el manifest y lo persiste. Devuelve el dict."""
    cfg = load_config()
    results_dir = results_dir or Path(cfg["paths"]["results_dir"])
    out_path = out_path or (results_dir / "manifest.json")

    files = _gather_results_files(results_dir)
    summaries = [_summarize_one(p) for p in files]

    manifest = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "results_dir": str(results_dir),
        "n_files": len(files),
        "summaries": summaries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    manifest = build_manifest()
    print(f"Manifest escrito con {manifest['n_files']} archivos.")
    for s in manifest["summaries"]:
        m = s.get("metrics", {})
        print(
            f"  {s['file']}: n={s.get('n_predictions', 0)}  "
            f"macro_f1={m.get('macro_f1', 0):.3f}  "
            f"sens={m.get('sensitivity', 0):.3f}  "
            f"spec={m.get('specificity', 0):.3f}"
        )


if __name__ == "__main__":
    main()
