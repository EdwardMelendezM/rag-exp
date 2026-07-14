"""CostTracker: acumula coste en USD por corrida y por matriz.

Lee los precios de config/base.yaml → pricing.<provider>.<model>.
Levanta CostCapExceeded si el total supera cost_cap_usd del config.

Uso:
    tracker = CostTracker()
    tracker.add(model="claude-sonnet-4-6", input_tokens=120, output_tokens=80)
    if tracker.exceeds_cap(): ...
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.config import load_config


class CostCapExceededError(RuntimeError):
    """Levantada cuando el coste acumulado supera el cap configurado."""


@dataclass
class CostTracker:
    total_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, *, model: str, input_tokens: int, output_tokens: int) -> float:
        """Suma el coste de una llamada. Devuelve el nuevo total."""
        price = self._price_for(model)
        cost = (input_tokens / 1000) * price["input"] + (output_tokens / 1000) * price["output"]
        self.total_usd += cost
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += 1
        return self.total_usd

    def exceeds_cap(self, cap_usd: float | None = None) -> bool:
        """True si el total supera el cap (None = leer de config)."""
        cap = self._cap(cap_usd)
        if cap <= 0:
            return False
        return self.total_usd >= cap

    def enforce_cap(self, cap_usd: float | None = None) -> None:
        """Lanza CostCapExceededError si se supera el cap."""
        cap = self._cap(cap_usd)
        if cap > 0 and self.total_usd >= cap:
            raise CostCapExceededError(
                f"Coste {self.total_usd:.4f} USD supera cap {cap:.2f} USD "
                f"tras {self.calls} llamadas"
            )

    def _price_for(self, model: str) -> dict[str, float]:
        cfg = load_config()
        pricing = cfg.get("pricing", {}).get("anthropic", {})
        if model not in pricing:
            raise KeyError(
                f"Modelo {model!r} sin precio configurado. "
                f"Añádelo a config/base.yaml → pricing.anthropic"
            )
        result: dict[str, float] = pricing[model]
        return result

    def _cap(self, override: float | None) -> float:
        if override is not None:
            return override
        cfg = load_config()
        return float(cfg.get("cost_cap_usd", 0.0))

    def reset(self) -> None:
        """Reinicia el tracker (útil entre folds)."""
        self.total_usd = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0
