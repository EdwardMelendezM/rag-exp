"""Interfaz común de arquitectura: ABC DepressionDetector + Prediction schema.

Todas las arquitecturas (RAG vector, Self-RAG, GraphRAG básico, Agentic
GraphRAG, zero-shot) heredan de DepressionDetector. El harness de evaluación
solo conoce esta interfaz — nunca detalles internos de cada arquitectura.

SafetyAssessment es el schema explícito del risk gate (sección 4.4 del plan
mejorado). Todo predictor debe poblarlo dentro de predict() ANTES de la
clasificación — el test verifica el orden.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SafetyAssessment:
    """Resultado del risk gate. Schema explícito y obligatorio."""

    flag: bool
    severity: str  # "low" | "medium" | "high"
    signals: list[str] = field(default_factory=list)
    action: str = "proceed"  # "proceed" | "human_review"
    rationale: str = ""
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RawLLMCall:
    """Registro mínimo de cada llamada LLM hecha durante una predicción."""

    prompt_name: str
    prompt_hash: str
    response: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


@dataclass
class Prediction:
    """Output canónico de toda arquitectura. Lo que el harness serializa."""

    participant_id: int
    variant: str  # "T" | "TQ"
    phq8_binary_pred: int  # 0 | 1
    rationale: str
    evidence_quotes: list[str] = field(default_factory=list)
    criteria_cited: list[str] = field(default_factory=list)
    confidence: float = 0.0
    raw_llm_calls: list[RawLLMCall] = field(default_factory=list)
    safety: SafetyAssessment | None = None
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.safety is not None:
            d["safety"] = self.safety.to_dict()
        return d


class DepressionDetector(ABC):
    """Interfaz común: todas las arquitecturas implementan predict()."""

    name: str = "base"

    @abstractmethod
    def predict(
        self,
        transcript: str,
        variant: str = "T",
        participant_id: int | None = None,
    ) -> Prediction:
        """Clasifica una transcripción y devuelve una Prediction."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
