"""Genera 5 folds estratificados sobre el set combinado (mock o real).

Estrategia:
- Cargamos TODAS las sesiones del source configurado.
- StratifiedKFold(n_splits=5, shuffle=True, random_state=seed) garantiza
  misma proporción de positivos en train y test de cada fold.
- Para cada fold escribe data/splits/fold_{i}.json con:
    {
      "fold": i,
      "train_pids": [...],
      "test_pids": [...],
      "seed": 42,
      "source": "mock"
    }
- El archivo data/splits/official_split.json es un placeholder para cuando
  se use el split oficial DAIC-WOZ (train/dev) — los labels de test no
  son públicos, por eso entrenamos solo sobre train+dev.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from src.data.loader import load_all_sessions
from src.utils.config import load_config


def generate_splits(n_folds: int = 5, seed: int | None = None) -> list[dict]:
    cfg = load_config()
    s = seed if seed is not None else cfg["seed"]

    sessions = load_all_sessions()
    if not sessions:
        raise RuntimeError("No hay sesiones cargadas. ¿Corriste generate_mock_data.py?")

    pids = [x["participant_id"] for x in sessions]
    labels = [x["phq8_binary"] for x in sessions]

    # StratifiedKFold requiere al menos n_splits clases de cada clase. Con 6
    # positivos y 5 folds, garantiza >=1 positivo por fold de test.
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=s)

    out_dir = Path(cfg["paths"]["splits_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    folds: list[dict] = []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(pids, labels)):
        train_pids = sorted(pids[i] for i in train_idx)
        test_pids = sorted(pids[i] for i in test_idx)
        payload = {
            "fold": fold_idx,
            "seed": s,
            "source": cfg["data"]["source"],
            "train_pids": train_pids,
            "test_pids": test_pids,
            # Conteos útiles para sanity-check rápido al cargar.
            "train_label_dist": dict(Counter(labels[i] for i in train_idx)),
            "test_label_dist": dict(Counter(labels[i] for i in test_idx)),
        }
        out = out_dir / f"fold_{fold_idx}.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        folds.append(payload)
        print(
            f"fold {fold_idx}: train={len(train_pids)} {payload['train_label_dist']}  "
            f"test={len(test_pids)} {payload['test_label_dist']}"
        )

    # Placeholder del split oficial DAIC-WOZ (train/dev). Se rellena cuando
    # se incorporen datos reales.
    official = {
        "seed": s,
        "source": cfg["data"]["source"],
        "train_pids": [],
        "dev_pids": [],
        "note": (
            "Placeholder — DAIC-WOZ test labels no son públicos. Rellenar desde data/processed/."
        ),
    }
    (out_dir / "official_split.json").write_text(
        json.dumps(official, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return folds


def main() -> None:
    folds = generate_splits()
    print(f"\nGenerados {len(folds)} folds en data/splits/")


if __name__ == "__main__":
    main()
