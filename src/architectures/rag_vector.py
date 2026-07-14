"""RAG vectorial: retrieval por coseno sobre KG aplanado a texto.

Pasos:
1. Carga el KG desde el grafo persistido.
2. Aplana cada arista a una línea de texto (`MDD HAS_SYMPTOM Anhedonia`).
3. Embebe TODAS las líneas una sola vez al inicio (cacheable).
4. En cada predicción: embebe el transcript, busca top-k por coseno,
   construye el prompt con el contexto, llama al LLM.

Aísla la variable "retrieval vectorial sobre KG" de los demás componentes
para que la comparación con el resto de arquitecturas sea limpia.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from src.architectures.base import DepressionDetector, Prediction, RawLLMCall
from src.embeddings import Embedder, EmbedderLike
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


def flatten_kg(graph: nx.DiGraph) -> list[str]:
    """Una línea por arista: `SOURCE RELATION TARGET`."""
    lines: list[str] = []
    for src, tgt, attrs in graph.edges(data=True):
        relation = attrs.get("relation", "RELATED_TO")
        src_name = graph.nodes[src].get("name", src)
        tgt_name = graph.nodes[tgt].get("name", tgt)
        lines.append(f"{src_name} {relation} {tgt_name}")
    return lines


def cosine_top_k(query: np.ndarray, docs: np.ndarray, k: int) -> list[int]:
    """Devuelve los índices de los docs con mayor similitud coseno al query."""
    # Asume docs y query ya normalizados.
    scores = docs @ query
    k = min(k, len(scores))
    # argpartition es O(n); luego ordenamos solo los k primeros.
    idx = np.argpartition(-scores, k - 1)[:k]
    # Orden descendente por score.
    return sorted(idx.tolist(), key=lambda i: -scores[i])


class RagVectorDetector(DepressionDetector):
    name = "rag_vector"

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
        self.graph = nx.read_gml(kg_path)
        self.docs = flatten_kg(self.graph)
        self.embedder = embedder or Embedder()
        # Embebemos una sola vez al inicio (no en cada predicción).
        self.doc_vectors = self.embedder.encode(self.docs)
        self.llm = llm
        self.prompts = prompts or PromptRegistry()
        self.top_k = top_k

    def predict(
        self,
        transcript: str,
        variant: str = "T",
        participant_id: int | None = None,
    ) -> Prediction:
        pid = participant_id if participant_id is not None else 0

        # 1. Safety gate.
        risk_prompt = self.prompts.load("risk_gate").format(transcript=transcript)
        safety = check_risk_signals_with_llm(transcript, self.llm, risk_prompt)

        # 2. Retrieval vectorial top-k.
        query_vec = self.embedder.encode([transcript])[0]
        idx = cosine_top_k(query_vec, self.doc_vectors, self.top_k)
        context_docs = [self.docs[i] for i in idx]
        context = "\n".join(f"- {d}" for d in context_docs)

        # 3. Clasificación con el contexto.
        classify_prompt = self.prompts.load("classify").format(
            transcript=transcript, context=context
        )
        result = self.llm.complete_json(classify_prompt, schema=_CLASSIFY_SCHEMA)

        metadata: dict[str, Any] = {
            "variant": variant,
            "context_docs": context_docs,
            "top_k": self.top_k,
        }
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
