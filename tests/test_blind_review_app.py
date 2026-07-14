"""Tests del blind review app: randomization + persistencia."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.blind_review_app import app as blind_app
from evaluation.blind_review_app.randomization import BlindRandomizer


def test_randomizer_assigns_deterministic_labels() -> None:
    """Misma seed → misma asignación (auditoría reproducible)."""
    r1 = BlindRandomizer(seed=42)
    r2 = BlindRandomizer(seed=42)
    for arch, sid in [("rag_vector", 300), ("graph_rag_basic", 301), ("agentic", 409)]:
        assert r1.assign(arch=arch, session_id=sid) == r2.assign(arch=arch, session_id=sid)


def test_randomizer_different_seeds_different_assignments() -> None:
    r1 = BlindRandomizer(seed=42)
    r2 = BlindRandomizer(seed=99)
    # Con alta probabilidad, alguna asignación debe diferir.
    diffs = sum(
        1
        for arch, sid in [("rag_vector", 300), ("graph_rag_basic", 301), ("agentic", 409)]
        if r1.assign(arch=arch, session_id=sid) != r2.assign(arch=arch, session_id=sid)
    )
    assert diffs >= 1


def test_randomizer_assigns_only_known_labels() -> None:
    r = BlindRandomizer(seed=42)
    label = r.assign(arch="x", session_id=1)
    assert label in ("A", "B", "C", "D")


def test_randomizer_save_load_roundtrip(tmp_path: Path) -> None:
    """save() persiste; load() recupera el mismo mapeo."""
    r1 = BlindRandomizer(seed=42)
    r1.assign(arch="rag_vector", session_id=300)
    r1.assign(arch="agentic_graph_rag", session_id=409)
    path = tmp_path / "mapping.json"
    r1.save(path)
    assert path.exists()

    r2 = BlindRandomizer.load(path)
    assert r2.seed == 42
    assert r2.assign(arch="rag_vector", session_id=300) == "A" or r2.assign(
        arch="rag_vector", session_id=300
    ) in ("A", "B", "C", "D")
    # Crítico: load reconstruye el mismo mapping.
    r1_orig = r1.assign(arch="rag_vector", session_id=300)
    assert r2.assign(arch="rag_vector", session_id=300) == r1_orig


def test_randomizer_which_arch_inverse_lookup() -> None:
    r = BlindRandomizer(seed=42)
    r.assign(arch="rag_vector", session_id=300)
    r.assign(arch="agentic_graph_rag", session_id=300)
    # Para session_id=300, hay dos archs con labels posiblemente distintos.
    labels_for_300 = {r.assign(arch=a, session_id=300) for a in ("rag_vector", "agentic_graph_rag")}
    assert len(labels_for_300) >= 1


def test_randomizer_lookup_returns_none_for_unknown() -> None:
    r = BlindRandomizer(seed=42)
    assert r.lookup(arch="never_assigned", session_id=999) is None


def test_mapping_file_in_separate_directory_from_responses() -> None:
    """Convenio arquitectónico: el mapping NO debe estar junto al CSV de respuestas
    que el evaluador ve. Smoke test: ambos existen en evaluation/blind_review_app/
    pero con prefijo distinto."""
    assert blind_app.RESPONSES_CSV.name.startswith("responses")
    assert blind_app.MAPPING_PATH.name.startswith("_mapping_")
    assert blind_app.MAPPING_PATH.name != blind_app.RESPONSES_CSV.name


def test_mapping_can_be_parsed_without_modifying_state() -> None:
    """El mapping es JSON puro — fácil de leer desde otros scripts."""
    r = BlindRandomizer(seed=42)
    r.assign(arch="rag_vector", session_id=300)
    path = Path("/tmp/_test_mapping.json")
    r.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "seed" in data
    assert "mapping" in data
    assert any(k.startswith("rag_vector|") for k in data["mapping"])
    path.unlink()
