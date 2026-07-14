"""Pipeline runner: orquesta dataset → arquitectura → resultados.

CLI:
    python -m src.pipeline_runner --arch rag_vector --variant T --fold 0 --limit 5
    python -m src.pipeline_runner --arch zero_shot_baseline --variant TQ --fold 0
    python -m src.pipeline_runner --matrix            # 5 archs x 2 variants x 5 folds
    python -m src.pipeline_runner --arch rag_vector --fold 0 --limit 2 --dry-run
    python -m src.pipeline_runner --arch rag_vector --fold 0 --resume

Flags:
    --arch       Nombre de la arquitectura (ver REGISTRY)
    --variant    "T" o "TQ" (default T)
    --fold       Índice del fold (0..4)
    --limit      Número máximo de sesiones a procesar
    --split      "test" (default) o "train"
    --dry-run    No gasta tokens; usa FakeLLMClient + FakeEmbedder
    --resume     Salta sesiones ya procesadas en el JSON de salida
    --matrix     Corre la matriz completa (5 archs x 2 variants x 5 folds)
    --cost-cap   Override del cap de USD (default = config/base.yaml)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.architectures.agentic_graph_rag import AgenticGraphRagDetector
from src.architectures.base import DepressionDetector
from src.architectures.graph_rag_basic import GraphRagBasicDetector
from src.architectures.rag_vector import RagVectorDetector
from src.architectures.self_rag_inspired import SelfRagInspiredDetector
from src.architectures.zero_shot_baseline import ZeroShotDetector
from src.cost_tracker import CostTracker
from src.data.loader import load_all_sessions
from src.embeddings import EmbedderLike, FakeEmbedder
from src.llm_client import FakeLLMClient, LLMClient, LLMClientLike
from src.prompt_registry import PromptRegistry
from src.utils.config import load_config

KG_PATH_KEY = "kg_store"


# --- Registry de arquitecturas -----------------------------------------


def _build_rag_vector(
    llm: LLMClientLike,
    prompts: PromptRegistry,
    kg_path: Path,
    embedder: EmbedderLike,
) -> RagVectorDetector:
    return RagVectorDetector(kg_path=kg_path, llm=llm, embedder=embedder, prompts=prompts)


def _build_zero_shot(
    llm: LLMClientLike,
    prompts: PromptRegistry,
    kg_path: Path,
    embedder: EmbedderLike,
) -> ZeroShotDetector:
    return ZeroShotDetector(llm=llm, prompts=prompts)


def _build_graph_rag_basic(
    llm: LLMClientLike,
    prompts: PromptRegistry,
    kg_path: Path,
    embedder: EmbedderLike,
) -> GraphRagBasicDetector:
    return GraphRagBasicDetector(kg_path=kg_path, llm=llm, prompts=prompts)


def _build_agentic_graph_rag(
    llm: LLMClientLike,
    prompts: PromptRegistry,
    kg_path: Path,
    embedder: EmbedderLike,
) -> AgenticGraphRagDetector:
    return AgenticGraphRagDetector(kg_path=kg_path, llm=llm, prompts=prompts)


def _build_self_rag_inspired(
    llm: LLMClientLike,
    prompts: PromptRegistry,
    kg_path: Path,
    embedder: EmbedderLike,
) -> SelfRagInspiredDetector:
    return SelfRagInspiredDetector(kg_path=kg_path, llm=llm, embedder=embedder, prompts=prompts)


REGISTRY: dict[str, Callable[..., DepressionDetector]] = {
    "zero_shot_baseline": _build_zero_shot,
    "rag_vector": _build_rag_vector,
    "graph_rag_basic": _build_graph_rag_basic,
    "agentic_graph_rag": _build_agentic_graph_rag,
    "self_rag_inspired": _build_self_rag_inspired,
}


# --- Carga de fold ----------------------------------------------------


def load_fold(fold_idx: int, splits_dir: Path) -> dict[str, Any]:
    path = splits_dir / f"fold_{fold_idx}.json"
    if not path.exists():
        raise FileNotFoundError(f"Fold no encontrado: {path}. ¿Corriste generate_splits.py?")
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


def sessions_for(fold: dict[str, Any], role: str, all_sessions: list[dict]) -> list[dict]:
    pids = fold[f"{role}_pids"]
    by_pid = {s["participant_id"]: s for s in all_sessions}
    return [by_pid[p] for p in pids if p in by_pid]


# --- Run -------------------------------------------------------------


def run_one(
    arch_name: str,
    variant: str,
    fold_idx: int,
    limit: int | None,
    split_role: str,
    dry_run: bool,
    resume: bool,
    cost_cap_usd: float | None,
    results_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Corre una configuración y devuelve un resumen."""
    if arch_name not in REGISTRY:
        raise ValueError(f"Arquitectura desconocida: {arch_name}. Disponibles: {list(REGISTRY)}")

    prompts = PromptRegistry()
    if dry_run:
        llm: Any = FakeLLMClient(
            responses={
                "shows symptoms consistent with": json.dumps(
                    {
                        "phq8_binary_pred": 0,
                        "rationale": "DRY-RUN stub",
                        "evidence_quotes": ["stub"],
                        "criteria_cited": [],
                        "confidence": 0.5,
                    }
                ),
                "suicidal ideation": json.dumps(
                    {
                        "flag": False,
                        "severity": "low",
                        "signals": [],
                        "rationale": "DRY-RUN stub",
                        "confidence": 0.1,
                    }
                ),
            }
        )
        embedder: Any = FakeEmbedder(dim=64)
    else:
        llm = LLMClient(cost_tracker=CostTracker())
        from src.embeddings import Embedder  # noqa: PLC0415

        embedder = Embedder()

    fold = load_fold(fold_idx, Path(cfg["paths"]["splits_dir"]))
    all_sessions = load_all_sessions()
    sessions = sessions_for(fold, split_role, all_sessions)

    if limit is not None:
        sessions = sessions[:limit]

    out_path = results_dir / f"{arch_name}_{variant}_fold{fold_idx}.json"
    if not dry_run:
        results_dir.mkdir(parents=True, exist_ok=True)

    # Cargar predicciones existentes si --resume.
    existing: list[dict[str, Any]] = []
    done_pids: set[int] = set()
    if resume and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        done_pids = {r["participant_id"] for r in existing}

    # Congelar prompts para detectar cambios accidentales durante la corrida.
    prompts.freeze(names=list({"risk_gate", "classify"}))

    # Construir detector.
    detector = REGISTRY[arch_name](
        llm=llm, prompts=prompts, kg_path=Path(cfg["paths"]["kg_store"]), embedder=embedder
    )

    new_results: list[dict[str, Any]] = []
    for s in sessions:
        pid = s["participant_id"]
        if pid in done_pids:
            continue
        transcript = s[f"transcript_{variant}"]
        start = time.perf_counter()
        pred = detector.predict(transcript=transcript, variant=variant, participant_id=pid)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        record = {
            **pred.to_dict(),
            "ground_truth": s["phq8_binary"],
            "phq8_score_gt": s["phq8_score"],
            "split": split_role,
            "arch": arch_name,
            "variant": variant,
            "fold": fold_idx,
            "elapsed_ms": elapsed_ms,
        }
        new_results.append(record)
        # Persistir incrementalmente para que --resume funcione.
        out_path.write_text(
            json.dumps(existing + new_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Cap de coste.
        if cost_cap_usd and cost_cap_usd > 0 and llm.cost_tracker.total_usd >= cost_cap_usd:
            print(f"  Cost cap {cost_cap_usd} USD alcanzado tras pid {pid}; abortando corrida.")
            break

    return {
        "arch": arch_name,
        "variant": variant,
        "fold": fold_idx,
        "split": split_role,
        "n_sessions": len(new_results),
        "n_skipped": len(done_pids),
        "total_cost_usd": llm.cost_tracker.total_usd,
        "out_path": str(out_path),
        "dry_run": dry_run,
    }


def run_matrix(
    architectures: list[str],
    variants: list[str],
    n_folds: int,
    limit: int | None,
    cost_cap_usd: float | None,
    results_dir: Path,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Corre la matriz completa (archs x variants x folds)."""
    summaries: list[dict[str, Any]] = []
    for arch in architectures:
        for variant in variants:
            for fold_idx in range(n_folds):
                print(f"\n=== {arch} | variant={variant} | fold={fold_idx} ===")
                summary = run_one(
                    arch_name=arch,
                    variant=variant,
                    fold_idx=fold_idx,
                    limit=limit,
                    split_role="test",
                    dry_run=True,  # matriz siempre en dry-run por seguridad
                    resume=False,
                    cost_cap_usd=cost_cap_usd,
                    results_dir=results_dir,
                    cfg=cfg,
                )
                summaries.append(summary)
                msg = (
                    f"  -> {summary['n_sessions']} sesiones, "
                    f"coste {summary['total_cost_usd']:.4f} USD"
                )
                print(msg)
    return summaries


# --- CLI -------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="rag-exp pipeline runner")
    p.add_argument("--arch", choices=list(REGISTRY), help="arquitectura a correr")
    p.add_argument("--variant", choices=["T", "TQ"], default="T")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--split", choices=["train", "test"], default="test")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--matrix", action="store_true")
    p.add_argument("--cost-cap", type=float, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config()
    results_dir = Path(cfg["paths"]["results_dir"])

    if args.matrix:
        summaries = run_matrix(
            architectures=list(REGISTRY.keys()),
            variants=["T", "TQ"],
            n_folds=5,
            limit=args.limit,
            cost_cap_usd=args.cost_cap,
            results_dir=results_dir,
            cfg=cfg,
        )
        manifest = results_dir / "manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nMatriz completada: {len(summaries)} corridas. Manifest en {manifest}")
        return 0

    if not args.arch:
        print("ERROR: --arch es obligatorio (o usa --matrix).", file=sys.stderr)
        return 2

    summary = run_one(
        arch_name=args.arch,
        variant=args.variant,
        fold_idx=args.fold,
        limit=args.limit,
        split_role=args.split,
        dry_run=args.dry_run,
        resume=args.resume,
        cost_cap_usd=args.cost_cap,
        results_dir=results_dir,
        cfg=cfg,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
