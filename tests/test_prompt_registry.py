"""Tests del PromptRegistry."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.prompt_registry import PromptNotFoundError, PromptRegistry


def test_registry_loads_known_prompt() -> None:
    """Carga classify.txt (existe en config/prompts/v1/)."""
    reg = PromptRegistry()
    text = reg.load("classify")
    assert "PHQ-8" in text or "depress" in text.lower()
    info = reg.version_info("classify")
    assert info.name == "classify"
    assert info.version == 1
    assert len(info.hash) == 64  # SHA256 hex


def test_registry_hash_is_stable_across_loads() -> None:
    """El mismo prompt siempre produce el mismo hash."""
    reg = PromptRegistry()
    reg.load("classify")
    h1 = reg.version_info("classify").hash
    reg.clear_cache()
    reg.load("classify")
    h2 = reg.version_info("classify").hash
    assert h1 == h2


def test_registry_unknown_prompt_raises(tmp_path: Path) -> None:
    """Prompt inexistente → PromptNotFoundError con mensaje claro."""
    reg = PromptRegistry(base_dir=tmp_path / "prompts")
    (tmp_path / "prompts" / "v1").mkdir(parents=True)
    with pytest.raises(PromptNotFoundError):
        reg.load("nonexistent")


def test_registry_freeze_then_change_raises(tmp_path: Path) -> None:
    """freeze() captura el hash; un cambio posterior al archivo lanza error."""
    base = tmp_path / "prompts" / "v1"
    base.mkdir(parents=True)
    target = base / "x.txt"
    target.write_text("version A", encoding="utf-8")
    reg = PromptRegistry(base_dir=tmp_path / "prompts")
    assert reg.load("x") == "version A"
    reg.freeze(names=["x"])
    # Modificar el archivo en disco (sin tocar el cache).
    target.write_text("version B", encoding="utf-8")
    reg.clear_cache()  # forzamos recarga
    with pytest.raises(RuntimeError, match="cambió después de freeze"):
        reg.load("x")


def test_registry_short_hash_is_12_chars() -> None:
    reg = PromptRegistry()
    reg.load("classify")
    assert len(reg.version_info("classify").short_hash()) == 12


def test_registry_version_info_unloaded_raises() -> None:
    reg = PromptRegistry()
    with pytest.raises(LookupError):
        reg.version_info("classify")  # nunca se cargó


def test_registry_supports_multiple_versions(tmp_path: Path) -> None:
    """Si existen v1 y v2 del mismo prompt, se sirven por separado."""
    base = tmp_path / "prompts"
    (base / "v1").mkdir(parents=True)
    (base / "v2").mkdir(parents=True)
    (base / "v1" / "x.txt").write_text("v1 content", encoding="utf-8")
    (base / "v2" / "x.txt").write_text("v2 content", encoding="utf-8")
    reg = PromptRegistry(base_dir=base)
    assert reg.load("x", version=1) == "v1 content"
    assert reg.load("x", version=2) == "v2 content"
    assert reg.version_info("x", 1).hash != reg.version_info("x", 2).hash
