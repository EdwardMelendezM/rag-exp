"""Self-RAG-inspired: aproximación prompt-based del Self-RAG de Asai et al. (2023).

DECISIÓN DE DISEÑO (ver docs/decisions/0002-self-rag-is-prompt-inspired.md):
NO reentrenamos reflection tokens (`[Retrieve]`, `[IsREL]`, `[IsSUP]`). En su
lugar elicitamos el mismo comportamiento con prompts separados. Esto preserva
la comparabilidad conceptual pero no es bit-equivalente al Self-RAG nativo.

Flujo:
1. Decidir si retrieve (yes/no) — LLM call #1
2. Si sí: recuperar contexto (mismo retrieval vectorial que RagVector), luego
   filtrar pasajes relevantes (LLM call #2, "relevant" / "irrelevant").
3. Generar draft classification (LLM call #3 con classify.txt).
4. Criticar el draft (LLM call #4 con self_rag_critique.txt).

Si retrieve=no, saltamos el retrieval y generamos directamente con classify.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.architectures.base import DepressionDetector, Prediction, RawLLMCall
from src.architectures.rag_vector import flatten_kg
from src.embeddings import Embedder, EmbedderLike
from src.llm_client import LLMClientLike
from src.prompt_registry import PromptRegistry
from src.safety.suicide_risk_gate import check_risk_signals_with_llm
from src.utils.config import load_config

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

_CRITIQUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}},
        "revised_confidence": {"type": "number"},
    },
    "required": ["supported", "revised_confidence"],
}


def _parse_yes_no(text: str) -> bool:
    """Interpreta la salida 'yes'/'no' del LLM, tolerando espacios y mayúsculas."""
    return text.strip().lower().startswith("y")


def _parse_relevant(text: str) -> bool:
    return text.strip().lower().startswith("r")


def _cosine_top_k(query: np.ndarray, docs: np.ndarray, k: int) -> list[int]:
    scores = docs @ query
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return sorted(idx.tolist(), key=lambda i: -scores[i])


class SelfRagInspiredDetector(DepressionDetector):
    """Aproximación prompt-based de Self-RAG (Asai et al., 2023)."""

    name = "self_rag_inspired"

    def __init__(
        self,
        kg_path: Path,
        llm: LLMClientLike,
        embedder: EmbedderLike | None = None,
        prompts: PromptRegistry | None = None,
        top_k: int = 5,
    ) -> None:
        if not kg_path.exists():
            raise FileNotFoundError(
                f"KG no encontrado en {kg_path}. Ejecuta: python -m knowledge_graph.build_graph"
            )
        import networkx as nx  # noqa: PLC0415

        self.graph = nx.read_gml(kg_path)
        self.docs = flatten_kg(self.graph)
        self.embedder = embedder or Embedder()
        self.doc_vectors = self.embedder.encode(self.docs)
        self.llm = llm
        self.prompts = prompts or PromptRegistry()
        self.top_k = top_k
        # Pre-cargar todos los prompts.
        for name in (
            "risk_gate",
            "self_rag_retrieve_decision",
            "self_rag_relevance",
            "classify",
            "self_rag_critique",
        ):
            self.prompts.load(name)

    def _retrieve(self, transcript: str) -> list[str]:
        """Retrieval vectorial — MISMO que RagVector para aislar la variable self-rag."""
        query_vec = self.embedder.encode([transcript])[0]
        idx = _cosine_top_k(query_vec, self.doc_vectors, self.top_k)
        return [self.docs[i] for i in idx]

    def _filter_relevant(self, transcript: str, passages: list[str]) -> list[str]:
        """Para cada pasaje, pide al LLM 'relevant' / 'irrelevant'."""
        relevance_prompt = self.prompts.load("self_rag_relevance")
        kept: list[str] = []
        for p in passages:
            resp = self.llm.complete(relevance_prompt.format(passage=p, transcript=transcript))
            if _parse_relevant(resp.text):
                kept.append(p)
        return kept

    def predict(
        self,
        transcript: str,
        variant: str = "T",
        participant_id: int | None = None,
    ) -> Prediction:
        pid = participant_id if participant_id is not None else 0

        # 1. Safety gate (siempre primero).
        risk_prompt = self.prompts.load("risk_gate").format(transcript=transcript)
        safety = check_risk_signals_with_llm(transcript, self.llm, risk_prompt)

        # 2. Decide si retrieve.
        decision_prompt = self.prompts.load("self_rag_retrieve_decision").format(
            transcript=transcript
        )
        decision_resp = self.llm.complete(decision_prompt)
        do_retrieve = _parse_yes_no(decision_resp.text)

        # 3. Retrieve + filtrar relevancia si toca.
        context_docs: list[str] = []
        if do_retrieve:
            context_docs = self._retrieve(transcript)
            context_docs = self._filter_relevant(transcript, context_docs)
        context = "\n".join(f"- {d}" for d in context_docs) if context_docs else "(no context)"

        # 4. Draft classification.
        classify_tmpl = self.prompts.load("classify")
        classify_prompt = classify_tmpl.format(transcript=transcript, context=context)
        draft = self.llm.complete_json(classify_prompt, schema=_CLASSIFY_SCHEMA)

        # 5. Critique.
        critique_prompt = self.prompts.load("self_rag_critique").format(
            draft=str(draft), context=context, transcript=transcript
        )
        critique = self.llm.complete_json(critique_prompt, schema=_CRITIQUE_SCHEMA)

        # Si el critique marca supported=False, anotamos en metadata pero
        # mantenemos la predicción del draft (es lo que haría Self-RAG nativo).
        metadata: dict[str, Any] = {
            "variant": variant,
            "retrieve_decision": "yes" if do_retrieve else "no",
            "context_docs": context_docs,
            "critique_supported": bool(critique.get("supported", True)),
            "critique_issues": list(critique.get("issues", [])),
        }
        if safety.action == "human_review":
            metadata["safety_blocked"] = True

        return Prediction(
            participant_id=pid,
            variant=variant,
            phq8_binary_pred=int(draft.get("phq8_binary_pred", 0)),
            rationale=str(draft.get("rationale", "")),
            evidence_quotes=list(draft.get("evidence_quotes", [])),
            criteria_cited=list(draft.get("criteria_cited", [])),
            confidence=float(critique.get("revised_confidence", draft.get("confidence", 0.0))),
            raw_llm_calls=[
                RawLLMCall(
                    prompt_name="risk_gate",
                    prompt_hash=self.prompts.version_info("risk_gate").short_hash(),
                    response="(see safety)",
                ),
                RawLLMCall(
                    prompt_name="self_rag_retrieve_decision",
                    prompt_hash=self.prompts.version_info(
                        "self_rag_retrieve_decision"
                    ).short_hash(),
                    response=decision_resp.text,
                ),
                RawLLMCall(
                    prompt_name="classify",
                    prompt_hash=self.prompts.version_info("classify").short_hash(),
                    response=str(draft),
                ),
                RawLLMCall(
                    prompt_name="self_rag_critique",
                    prompt_hash=self.prompts.version_info("self_rag_critique").short_hash(),
                    response=str(critique),
                ),
            ],
            safety=safety,
            cost_usd=self.llm.cost_tracker.total_usd,
            metadata=metadata,
        )


# Alias para exponer el factory en el registry con un nombre más legible.
def _build_self_rag_inspired(
    llm: LLMClientLike,
    prompts: PromptRegistry,
    kg_path: Path,
    embedder: EmbedderLike,
) -> SelfRagInspiredDetector:
    cfg = load_config()
    _ = cfg  # cfg se usa indirectamente via config en los prompts
    return SelfRagInspiredDetector(kg_path=kg_path, llm=llm, embedder=embedder, prompts=prompts)
