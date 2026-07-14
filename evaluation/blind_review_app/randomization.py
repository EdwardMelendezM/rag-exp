"""Randomización ciega: cada (arch, session) recibe un label A/B/C/D fijo.

El mapeo real ↔ label se persiste en un archivo SEPARADO del CSV de
respuestas del evaluador. El evaluador solo ve los labels; el investigador
usa el mapping para reconstruir qué arquitectura puntúo cada label.

Uso:
    rng = BlindRandomizer(seed=42)
    label = rng.assign(arch="rag_vector", session_id=300)  # "A"
    rng.save(Path("evaluation/blind_review_app/_mapping_42.json"))
    # El día que quieras reconstruir:
    rng.lookup(arch="rag_vector", session_id=300)  # "A"
    rng.which_arch(label="A", session_id=300)  # "rag_vector"
"""

from __future__ import annotations

import json
import random
from pathlib import Path

_LABELS = ("A", "B", "C", "D")


class BlindRandomizer:
    """Asigna labels A/B/C/D de forma reproducible a (arch, session_id)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._mapping: dict[tuple[str, int], str] = {}
        self._rng = random.Random(seed)

    def assign(self, *, arch: str, session_id: int) -> str:
        """Devuelve el label para esta combinación. Determinista."""
        key = (arch, session_id)
        if key not in self._mapping:
            self._mapping[key] = self._rng.choice(_LABELS)
        return self._mapping[key]

    def lookup(self, *, arch: str, session_id: int) -> str | None:
        return self._mapping.get((arch, session_id))

    def which_arch(self, *, label: str, session_id: int) -> str | None:
        """Inverso: dado un label y session_id, devuelve el arch original."""
        for (a, s), lbl in self._mapping.items():
            if lbl == label and s == session_id:
                return a
        return None

    def save(self, path: Path) -> None:
        """Persiste el mapeo (NO debe ser visible al evaluador)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "seed": self.seed,
            "mapping": {f"{a}|{s}": lbl for (a, s), lbl in self._mapping.items()},
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BlindRandomizer:
        data = json.loads(path.read_text(encoding="utf-8"))
        rng = cls(seed=int(data["seed"]))
        for k, v in data["mapping"].items():
            arch, sid = k.split("|", 1)
            rng._mapping[(arch, int(sid))] = v
        return rng
