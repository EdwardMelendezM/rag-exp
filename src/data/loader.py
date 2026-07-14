"""Cargador unificado de sesiones: elige mock vs real según config/base.yaml.

Interfaz:
    load_session(pid)             -> dict con T, TQ, label, score
    load_all_sessions()           -> list[dict]
    iter_split(split_name)        -> iterator de dicts sobre train/dev/test

El loader real (DAIC-WOZ) está documentado pero NO implementado — depende
del DUA del usuario. Cuando se tengan datos reales, basta con rellenar
_load_real_session() en este mismo módulo.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from src.utils.config import load_config


class DataSourceError(NotImplementedError):
    """Levantada cuando se pide un loader real sin datos disponibles."""


def load_session(participant_id: int) -> dict[str, Any]:
    """Devuelve la sesión `participant_id` del source configurado."""
    cfg = load_config()
    source = cfg["data"]["source"]
    if source == "mock":
        return _load_mock_session(participant_id)
    if source == "real":
        return _load_real_session(participant_id)
    raise DataSourceError(f"data.source desconocido: {source!r}")


def load_all_sessions() -> list[dict[str, Any]]:
    """Devuelve todas las sesiones del source configurado."""
    cfg = load_config()
    source = cfg["data"]["source"]
    if source == "mock":
        return _load_all_mock()
    if source == "real":
        return _load_all_real()
    raise DataSourceError(f"data.source desconocido: {source!r}")


def iter_split(name: str) -> Iterator[dict[str, Any]]:
    """Itera las sesiones del split indicado: 'train' | 'dev' | 'test'."""
    sessions = load_all_sessions()
    for s in sessions:
        if s.get("split_role") == name:
            yield s


# --- Mock ----------------------------------------------------------------


def _mock_path() -> Path:
    cfg = load_config()
    return Path(cfg["paths"]["mock_dir"]) / "sessions.json"


def _load_mock_session(pid: int) -> dict[str, Any]:
    path = _mock_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} no existe. Ejecuta: python scripts/generate_mock_data.py")
    sessions = cast("list[dict[str, Any]]", json.loads(path.read_text(encoding="utf-8")))
    for s in sessions:
        if s["participant_id"] == pid:
            return s
    raise KeyError(f"Participante {pid} no está en {path}")


def _load_all_mock() -> list[dict[str, Any]]:
    path = _mock_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} no existe. Ejecuta: python scripts/generate_mock_data.py")
    return cast("list[dict[str, Any]]", json.loads(path.read_text(encoding="utf-8")))


# --- Real (stub) ---------------------------------------------------------


def _load_real_session(pid: int) -> dict[str, Any]:  # pragma: no cover - stub
    raise DataSourceError(
        "Loader real no implementado. Coloca DAIC-WOZ en data/raw/ y rellena "
        "esta función usando el pipeline adbailey1/daic_woz_process."
    )


def _load_all_real() -> list[dict[str, Any]]:  # pragma: no cover - stub
    raise DataSourceError(
        "Loader real no implementado. Coloca DAIC-WOZ en data/raw/ y rellena "
        "esta función usando el pipeline adbailey1/daic_woz_process."
    )
