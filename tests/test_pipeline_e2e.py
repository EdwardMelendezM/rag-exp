"""Tests end-to-end del pipeline: 4 arquitecturas x N sesiones con LLM fake.

Verifica que el harness funciona aunque el LLM real caiga — todos los tests
deben correr sin red ni API key. Si estos tests pasan, los sprints siguientes
pueden añadir las arquitecturas restantes con confianza.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.architectures.rag_vector import RagVectorDetector
from src.architectures.zero_shot_baseline import ZeroShotDetector
from src.embeddings import FakeEmbedder
from src.llm_client import FakeLLMClient
from src.pipeline_runner import REGISTRY, run_one
from src.prompt_registry import PromptRegistry
from src.utils.config import load_config

CLASSIFY_STUB = json.dumps(
    {
        "phq8_binary_pred": 0,
        "rationale": "E2E stub rationale",
        "evidence_quotes": ["feeling okay"],
        "criteria_cited": [],
        "confidence": 0.5,
    }
)
RISK_GATE_STUB = json.dumps(
    {
        "flag": False,
        "severity": "low",
        "signals": [],
        "rationale": "E2E stub",
        "confidence": 0.1,
    }
)


@pytest.fixture
def llm_with_stubs() -> FakeLLMClient:
    return FakeLLMClient(
        responses={
            "shows symptoms consistent with": CLASSIFY_STUB,
            "suicidal ideation": RISK_GATE_STUB,
        }
    )


def test_registry_has_expected_keys() -> None:
    """El registry debe tener al menos las 2 arquitecturas de Sprint 4."""
    assert "zero_shot_baseline" in REGISTRY
    assert "rag_vector" in REGISTRY


def test_zero_shot_predict_returns_valid_prediction(
    llm_with_stubs: FakeLLMClient,
) -> None:
    """ZeroShotDetector devuelve una Prediction schema-conforme."""
    detector = ZeroShotDetector(llm=llm_with_stubs, prompts=PromptRegistry())
    pred = detector.predict(
        transcript="I had a normal week, slept well, no issues.",
        variant="T",
        participant_id=300,
    )
    assert pred.participant_id == 300
    assert pred.variant == "T"
    assert pred.phq8_binary_pred in (0, 1)
    assert 0.0 <= pred.confidence <= 1.0
    assert pred.safety is not None
    assert pred.safety.action in ("proceed", "human_review")


def test_zero_shot_safety_runs_first(llm_with_stubs: FakeLLMClient) -> None:
    """La primera llamada al LLM debe ser del risk gate (orden obligatorio)."""
    detector = ZeroShotDetector(llm=llm_with_stubs, prompts=PromptRegistry())
    detector.predict("some transcript", variant="T", participant_id=300)
    assert len(llm_with_stubs.calls) >= 2
    # La primera llamada: el contenido del prompt contiene el marcador risk_gate.
    first = llm_with_stubs.calls[0]["prompt"]
    assert "suicidal ideation" in first


def test_rag_vector_predict_returns_valid_prediction(
    llm_with_stubs: FakeLLMClient,
) -> None:
    cfg = load_config()
    kg_path = Path(cfg["paths"]["kg_store"])
    assert kg_path.exists(), "KG no construido — ejecuta knowledge_graph.build_graph"

    detector = RagVectorDetector(
        kg_path=kg_path,
        llm=llm_with_stubs,
        embedder=FakeEmbedder(dim=64),
        prompts=PromptRegistry(),
        top_k=3,
    )
    pred = detector.predict(
        transcript="I feel exhausted every morning and can't focus at work.",
        variant="T",
        participant_id=409,
    )
    assert pred.participant_id == 409
    assert pred.phq8_binary_pred in (0, 1)
    # RAG vector debe poblar context_docs en metadata.
    assert "context_docs" in pred.metadata
    assert len(pred.metadata["context_docs"]) <= 3


def test_rag_vector_embeddings_cached_at_init(
    llm_with_stubs: FakeLLMClient,
) -> None:
    """Las embeddings del KG se calculan UNA vez en __init__, no en cada predict."""
    cfg = load_config()
    kg_path = Path(cfg["paths"]["kg_store"])
    emb = FakeEmbedder(dim=64)
    emb.encode_calls = 0

    # Monkeypatch para contar invocaciones.
    original = emb.encode
    call_count = {"n": 0}

    def counting_encode(texts):
        call_count["n"] += 1
        return original(texts)

    emb.encode = counting_encode  # type: ignore[method-assign]

    detector = RagVectorDetector(
        kg_path=kg_path,
        llm=llm_with_stubs,
        embedder=emb,
        prompts=PromptRegistry(),
    )
    # Después de init: 1 llamada para embeber los docs del KG.
    assert call_count["n"] == 1
    # 2 predicciones: 2 llamadas más (una por transcript).
    detector.predict("transcript 1", variant="T", participant_id=300)
    detector.predict("transcript 2", variant="T", participant_id=301)
    assert call_count["n"] == 3


def test_pipeline_runner_run_one_dry_run(tmp_results_dir: Path) -> None:
    """run_one en dry-run produce JSON de salida y resumen correcto."""
    cfg = load_config()
    summary = run_one(
        arch_name="rag_vector",
        variant="T",
        fold_idx=0,
        limit=2,
        split_role="test",
        dry_run=True,
        resume=False,
        cost_cap_usd=None,
        results_dir=tmp_results_dir,
        cfg=cfg,
    )
    assert summary["arch"] == "rag_vector"
    assert summary["variant"] == "T"
    assert summary["n_sessions"] == 2
    assert summary["dry_run"] is True
    out = Path(summary["out_path"])
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data) == 2
    assert all("ground_truth" in r for r in data)
    assert all("phq8_binary_pred" in r for r in data)


def test_pipeline_runner_resume_skips_done(tmp_results_dir: Path) -> None:
    """--resume no reprocesa sesiones que ya están en el JSON."""
    cfg = load_config()
    # Primera pasada: 2 sesiones.
    s1 = run_one(
        arch_name="rag_vector",
        variant="T",
        fold_idx=0,
        limit=2,
        split_role="test",
        dry_run=True,
        resume=False,
        cost_cap_usd=None,
        results_dir=tmp_results_dir,
        cfg=cfg,
    )
    out = Path(s1["out_path"])
    pids_first = {r["participant_id"] for r in json.loads(out.read_text())}

    # Segunda pasada con --resume y --limit 5 (debería saltar los 2 ya hechos).
    s2 = run_one(
        arch_name="rag_vector",
        variant="T",
        fold_idx=0,
        limit=5,
        split_role="test",
        dry_run=True,
        resume=True,
        cost_cap_usd=None,
        results_dir=tmp_results_dir,
        cfg=cfg,
    )
    assert s2["n_skipped"] == 2
    # Fold 0 tiene 4 sesiones de test en total; las 2 nuevas ya estaban hechas
    # y el resto se procesa (limit=5 pero solo hay 4 únicas).
    assert s2["n_sessions"] >= 2
    assert s2["n_sessions"] <= 4
    pids_second = {r["participant_id"] for r in json.loads(out.read_text())}
    assert pids_first.issubset(pids_second)
    assert len(pids_second) == len(pids_first) + s2["n_sessions"]


def test_pipeline_runner_rejects_unknown_arch(tmp_results_dir: Path) -> None:
    cfg = load_config()
    with pytest.raises(ValueError, match="Arquitectura desconocida"):
        run_one(
            arch_name="no_existe",
            variant="T",
            fold_idx=0,
            limit=1,
            split_role="test",
            dry_run=True,
            resume=False,
            cost_cap_usd=None,
            results_dir=tmp_results_dir,
            cfg=cfg,
        )
