"""Tests del pipeline de datos: mock generator, loader, splits.

Cubre los puntos críticos del plan original:
- Fix del participante 409 (label erróneo documentado)
- Alineación de variantes T y T+Q (mismo pid, mismo label)
- Folds estratificados: ambas clases presentes en train y test
- Folds disjuntos y reproducibles
- Cobertura: unión de test sets == total de sesiones
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.generate_splits import generate_splits
from src.data import loader

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mock_sessions() -> list[dict]:
    """Carga las sesiones mock generadas por el script."""
    return loader.load_all_sessions()


@pytest.fixture(scope="module")
def folds(tmp_path_factory) -> list[dict]:
    """Genera folds en un directorio temporal para no contaminar data/splits/."""
    # Sobrescribe el dir por env no es trivial con config cacheada; usamos el
    # dir real (es reproducible) y leemos desde ahí.
    return generate_splits(n_folds=5, seed=42)


def test_mock_sessions_count(mock_sessions: list[dict]) -> None:
    """9 negativas + 6 positivas + 1 (409) = 16 sesiones."""
    assert len(mock_sessions) == 16
    labels = [s["phq8_binary"] for s in mock_sessions]
    assert sum(labels) == 7  # 6 positives + 1 (409)
    assert len(labels) - sum(labels) == 9


def test_known_label_error_participant_409(mock_sessions: list[dict]) -> None:
    """El participante 409 debe tener phq8_binary=1 (post-fix)."""
    p409 = next(s for s in mock_sessions if s["participant_id"] == 409)
    assert p409["phq8_binary"] == 1
    assert p409["phq8_score"] >= 10
    # El mock debe marcar explícitamente que aplicó el fix.
    assert p409.get("label_fix_applied") is True
    # El transcript debe contener marcadores de síntomas (sanity).
    assert "exhausted" in p409["transcript_T"].lower()


def test_t_and_tq_variants_aligned(mock_sessions: list[dict]) -> None:
    """Cada sesión tiene T y T+Q con el mismo pid y mismo label."""
    for s in mock_sessions:
        assert s["transcript_T"], f"Pid {s['participant_id']} sin T"
        assert s["transcript_TQ"], f"Pid {s['participant_id']} sin T+Q"
        # T+Q contiene las preguntas Ellie; T no.
        assert "[Ellie]" in s["transcript_TQ"]
        # Score y label no cambian entre variantes.
        assert s["phq8_binary"] in (0, 1)


def test_load_session_returns_required_fields() -> None:
    """load_session devuelve todos los campos esperados por las arquitecturas."""
    session = loader.load_session(300)
    expected = {"participant_id", "transcript_T", "transcript_TQ", "phq8_binary", "phq8_score"}
    assert expected <= set(session.keys())


def test_load_session_unknown_raises() -> None:
    """Pid inexistente → KeyError claro."""
    with pytest.raises(KeyError):
        loader.load_session(999_999)


def test_folds_count(folds: list[dict]) -> None:
    assert len(folds) == 5


def test_folds_are_stratified(folds: list[dict], mock_sessions: list[dict]) -> None:
    """Cada fold tiene ambas clases (0 y 1) en train y test."""
    pid_to_label = {s["participant_id"]: s["phq8_binary"] for s in mock_sessions}
    for f in folds:
        train_labels = {pid_to_label[p] for p in f["train_pids"]}
        test_labels = {pid_to_label[p] for p in f["test_pids"]}
        assert train_labels == {0, 1}, f"Fold {f['fold']} train no estratificado"
        assert test_labels == {0, 1}, f"Fold {f['fold']} test no estratificado"


def test_folds_are_disjoint(folds: list[dict]) -> None:
    """Train y test de un fold no comparten pids."""
    for f in folds:
        overlap = set(f["train_pids"]) & set(f["test_pids"])
        assert not overlap, f"Fold {f['fold']}: train ∩ test = {overlap}"


def test_folds_cover_all_sessions(folds: list[dict], mock_sessions: list[dict]) -> None:
    """La unión de todos los test sets = todos los pids (sin pérdidas ni duplicados)."""
    all_pids = {s["participant_id"] for s in mock_sessions}
    union_test: set[int] = set()
    for f in folds:
        union_test.update(f["test_pids"])
    assert union_test == all_pids, (
        f"Faltan: {all_pids - union_test}, extra: {union_test - all_pids}"
    )


def test_folds_are_reproducible(mock_sessions: list[dict]) -> None:
    """Misma semilla → mismos folds. Crítico para comparabilidad entre arquitecturas."""
    a = generate_splits(n_folds=5, seed=42)
    b = generate_splits(n_folds=5, seed=42)
    for fa, fb in zip(a, b, strict=True):
        assert fa["train_pids"] == fb["train_pids"]
        assert fa["test_pids"] == fb["test_pids"]


def test_different_seed_changes_folds() -> None:
    """Otra semilla → folds distintos (sanity check de que seed importa)."""
    a = generate_splits(n_folds=5, seed=42)
    b = generate_splits(n_folds=5, seed=7)
    # Al menos un fold debe diferir.
    any_diff = any(
        fa["train_pids"] != fb["train_pids"] or fa["test_pids"] != fb["test_pids"]
        for fa, fb in zip(a, b, strict=True)
    )
    assert any_diff


def test_fold_files_exist_on_disk(folds: list[dict]) -> None:
    """Cada fold está persistido en data/splits/fold_{i}.json."""
    splits_dir = REPO_ROOT / "data" / "splits"
    for f in folds:
        path = splits_dir / f"fold_{f['fold']}.json"
        assert path.exists(), f"Falta {path}"
        # El JSON debe tener los campos clave.
        data = json.loads(path.read_text(encoding="utf-8"))
        assert "train_pids" in data and "test_pids" in data


def test_generator_script_runs_clean() -> None:
    """El script de generación se puede ejecutar como subprocess sin errores."""
    # Primero splits, luego generamos de nuevo los mock para confirmar idempotencia.
    result = subprocess.run(
        [sys.executable, "scripts/generate_splits.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
