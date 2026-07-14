"""Carga única del fichero config/base.yaml con caché y resolución de paths."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Raíz del repo: src/utils/config.py -> src/utils -> src -> <raíz>
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "base.yaml"


@lru_cache(maxsize=1)
def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Lee config/base.yaml y resuelve paths relativos a la raíz del repo."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Config no encontrado: {path}. Copia config/base.yaml o ajusta config_path."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _resolve_paths(raw, base=path.parent.parent)


def _resolve_paths(cfg: dict[str, Any], base: Path) -> dict[str, Any]:
    """Convierte strings bajo cfg['paths'] en Path absolutos relativos al repo."""
    if "paths" in cfg and isinstance(cfg["paths"], dict):
        for k, v in cfg["paths"].items():
            if isinstance(v, str):
                cfg["paths"][k] = (base / v).resolve()
    return cfg


def repo_root() -> Path:
    """Devuelve la raíz del repositorio (donde vive pyproject.toml)."""
    return REPO_ROOT
