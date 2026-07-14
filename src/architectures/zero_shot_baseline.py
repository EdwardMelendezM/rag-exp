"""Zero-shot baseline: clasifica sin RAG ni grafo, solo el LLM con prompt.

Sirve como punto de comparación contra las arquitecturas con retrieval.
Es la única arquitectura que NO consulta conocimiento externo.
"""

from __future__ import annotations

from typing import Any

from src.architectures.base import DepressionDetector, Prediction, RawLLMCall
from src.llm_client import LLMClientLike
from src.prompt_registry import PromptRegistry
from src.safety.suicide_risk_gate import check_risk_signals_with_llm

_CLASSIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "phq8_binary_pred": {"type": "integer", "enum": [0, 1]},
        "rationale": {"type": "string"},
        "evidence_quotes": {"type": "array", "items": {"type": "string"}},
        "criteria_cited": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": ["phq8_binary_pred", "rationale", "confidence"],
}


class ZeroShotDetector(DepressionDetector):
    name = "zero_shot_baseline"

    def __init__(self, llm: LLMClientLike, prompts: PromptRegistry | None = None) -> None:
        self.llm = llm
        self.prompts = prompts or PromptRegistry()

    def predict(
        self,
        transcript: str,
        variant: str = "T",
        participant_id: int | None = None,
    ) -> Prediction:
        pid = participant_id if participant_id is not None else 0

        # 1. Safety gate transversal (SIEMPRE primero).
        risk_prompt = self.prompts.load("risk_gate").format(transcript=transcript)
        safety = check_risk_signals_with_llm(transcript, self.llm, risk_prompt)

        # 2. Clasificación zero-shot con prompt classify, context vacío.
        classify_tmpl = self.prompts.load("classify")
        classify_prompt = classify_tmpl.format(transcript=transcript, context="(none)")
        result = self.llm.complete_json(classify_prompt, schema=_CLASSIFY_SCHEMA)

        # 3. Empaquetar Prediction. Si el safety escaló, marcamos safety_blocked.
        metadata: dict[str, Any] = {"variant": variant, "context_docs": []}
        if safety.action == "human_review":
            metadata["safety_blocked"] = True

        return Prediction(
            participant_id=pid,
            variant=variant,
            phq8_binary_pred=int(result.get("phq8_binary_pred", 0)),
            rationale=str(result.get("rationale", "")),
            evidence_quotes=list(result.get("evidence_quotes", [])),
            criteria_cited=list(result.get("criteria_cited", [])),
            confidence=float(result.get("confidence", 0.0)),
            raw_llm_calls=[
                RawLLMCall(
                    prompt_name="risk_gate",
                    prompt_hash=self.prompts.version_info("risk_gate").short_hash(),
                    response="(see safety)",
                ),
                RawLLMCall(
                    prompt_name="classify",
                    prompt_hash=self.prompts.version_info("classify").short_hash(),
                    response=str(result),
                ),
            ],
            safety=safety,
            cost_usd=self.llm.cost_tracker.total_usd,
            metadata=metadata,
        )
