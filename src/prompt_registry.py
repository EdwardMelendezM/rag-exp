"""PromptRegistry: carga prompts versionados con hash para reproducibilidad.

Cada prompt vive en config/prompts/v{N}/{name}.txt. El registry computa el
SHA256 del contenido y permite congelarlo (freeze) para que cualquier
cambio accidental entre invocaciones dentro de una misma corrida lance error.

Uso:
    reg = PromptRegistry()
    template = reg.load("classify", version=1)        # str
    reg.freeze()                                       # bloquea más loads
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from src.utils.config import load_config


@dataclass(frozen=True)
class PromptVersion:
    """Identidad inmutable de un prompt cargado."""

    name: str
    version: int
    path: Path
    hash: str

    def short_hash(self) -> str:
        """Primeros 12 chars del SHA256 — legible en logs."""
        return self.hash[:12]


class PromptNotFoundError(FileNotFoundError):
    """El prompt pedido no existe en config/prompts/."""


class PromptRegistry:
    """Carga perezosamente y cachea prompts versionados."""

    def __init__(self, base_dir: Path | None = None) -> None:
        cfg = load_config()
        if base_dir is None:
            base_dir = Path(cfg["paths"]["config_dir"]) / "prompts"
        self.base_dir = base_dir
        self._cache: dict[tuple[str, int], PromptVersion] = {}
        self._frozen_hashes: dict[tuple[str, int], str] = {}

    def load(self, name: str, version: int | None = None) -> str:
        """Lee el prompt del disco, lo cachea y devuelve su contenido."""
        if version is None:
            version = self._default_version()
        key = (name, version)
        if key not in self._cache:
            path = self.base_dir / f"v{version}" / f"{name}.txt"
            if not path.exists():
                raise PromptNotFoundError(f"Prompt {name!r} v{version} no encontrado en {path}")
            text = path.read_text(encoding="utf-8")
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            self._cache[key] = PromptVersion(name, version, path, h)

        pv = self._cache[key]
        if key in self._frozen_hashes and self._frozen_hashes[key] != pv.hash:
            raise RuntimeError(
                f"Prompt {name!r} v{version} cambió después de freeze() "
                f"(esperado {self._frozen_hashes[key][:12]}, "
                f"actual {pv.short_hash()}). Esto rompe reproducibilidad."
            )
        return pv.path.read_text(encoding="utf-8")

    def version_info(self, name: str, version: int | None = None) -> PromptVersion:
        """Devuelve la metadata del prompt cacheado (lanza si no fue load()'d)."""
        if version is None:
            version = self._default_version()
        try:
            return self._cache[(name, version)]
        except KeyError as exc:
            raise LookupError(f"Prompt {name!r} v{version} no se ha cargado todavía") from exc

    def freeze(self, names: list[str] | None = None, version: int | None = None) -> None:
        """Congela los hashes de los prompts nombrados. Cambios futuros lanzan."""
        version = version or self._default_version()
        if names is None:
            names = [n for (n, v) in self._cache if v == version]
        for name in names:
            key = (name, version)
            if key not in self._cache:
                # Carga perezosa para que freeze() funcione antes de usar.
                self.load(name, version)
            self._frozen_hashes[key] = self._cache[key].hash

    def _default_version(self) -> int:
        cfg = load_config()
        return int(cfg.get("prompt_registry", {}).get("version", 1))

    def clear_cache(self) -> None:
        """Limpia solo el cache de prompts cargados. NO toca los freeze.

        Útil para tests que quieren forzar una relectura del fichero en disco
        sin perder los hashes congelados.
        """
        self._cache.clear()
