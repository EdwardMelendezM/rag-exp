"""GraphRAG básico: retrieval por subgrafo, sin loop de refinamiento.

Esta es la versión "ablation sin loop" comparada contra el Agentic GraphRAG
(Sprint 6). La única diferencia intencional con la versión agentic es la
ausencia de módulos de evaluación y refinamiento de estrategia.

Pasos:
1. Entity linking: keywords (sobre nombres de nodos del KG) + LLM de respaldo
   para casos ambiguos (prompt entity_linking.txt).
2. Expansión del subgrafo por BFS hasta depth=2 desde las entidades linkadas.
3. Serialización del subgrafo a texto (líneas: `SOURCE RELATION TARGET`).
4. Clasificación con prompt graph_rag_classify.txt que recibe contexto del grafo.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import networkx as nx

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

_LINK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "linked_entity_ids": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["linked_entity_ids"],
}


def keyword_link(transcript: str, graph: nx.DiGraph) -> list[str]:
    """Entity linking barato: si CUALQUIER palabra del nombre aparece en el transcript.

    Más permisivo que substring exacto — captura menciones parciales como
    "depressed" cuando el nombre es "Depressed Mood". Mantén una longitud
    mínima de palabra para evitar falsos positivos (artículos, preposiciones).
    """
    text = transcript.lower()
    words = set(w for w in text.split() if len(w) >= 4)
    hits: list[str] = []
    for nid, attrs in graph.nodes(data=True):
        name = str(attrs.get("name", nid)).lower()
        name_words = {w for w in name.split() if len(w) >= 4}
        if name_words and (name_words & words):
            hits.append(nid)
    return hits


def expand_subgraph(graph: nx.DiGraph, seeds: list[str], depth: int = 2) -> nx.DiGraph:
    """BFS hasta `depth` desde los seeds, devolviendo el subgrafo inducido."""
    visited: set[str] = set(seeds)
    queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
    while queue:
        node, d = queue.popleft()
        if d >= depth:
            continue
        # Considerar tanto sucesores como predecesores (grafo "vecindad").
        for nbr in set(graph.successors(node)) | set(graph.predecessors(node)):
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, d + 1))
    return graph.subgraph(visited).copy()


def subgraph_to_text(sub: nx.DiGraph) -> str:
    """Serializa un subgrafo a texto: lista de aristas."""
    lines = ["Entities:"]
    for nid, attrs in sub.nodes(data=True):
        name = attrs.get("name", nid)
        ntype = attrs.get("type", "UNKNOWN")
        lines.append(f"  - {nid} ({ntype}): {name}")
    lines.append("Relations:")
    for src, tgt, attrs in sub.edges(data=True):
        rel = attrs.get("relation", "RELATED_TO")
        lines.append(f"  - {src} --[{rel}]--> {tgt}")
    return "\n".join(lines)


class GraphRagBasicDetector(DepressionDetector):
    name = "graph_rag_basic"

    def __init__(
        self,
        kg_path: Path,
        llm: LLMClientLike,
        prompts: PromptRegistry | None = None,
        depth: int = 2,
    ) -> None:
        if not kg_path.exists():
            raise FileNotFoundError(
                f"KG no encontrado en {kg_path}. Ejecuta: python -m knowledge_graph.build_graph"
            )
        self.graph = nx.read_gml(kg_path)
        self.llm = llm
        self.prompts = prompts or PromptRegistry()
        self.depth = depth
        # Pre-cargar todos los prompts para que version_info() funcione siempre.
        for name in ("risk_gate", "entity_linking", "graph_rag_classify"):
            self.prompts.load(name)

    def _entity_linking(self, transcript: str) -> list[str]:
        """Multi-etapa: keywords + LLM solo si keywords no encontró nada."""
        hits = keyword_link(transcript, self.graph)
        if hits:
            return hits
        # Fallback LLM. Pedimos al modelo que elija entre los ids del grafo.
        candidate_ids = list(self.graph.nodes())
        prompt = self.prompts.load("entity_linking").format(
            candidates=",".join(candidate_ids), transcript=transcript
        )
        result = self.llm.complete_json(prompt, schema=_LINK_SCHEMA)
        linked = result.get("linked_entity_ids", [])
        # Filtrar ids que existan en el grafo (defensiva).
        return [eid for eid in linked if eid in self.graph]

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

        # 2. Entity linking + expansión de subgrafo.
        entities = self._entity_linking(transcript)
        sub = expand_subgraph(self.graph, entities, depth=self.depth)
        context = subgraph_to_text(sub) if sub.number_of_edges() > 0 else "(empty subgraph)"

        # 3. Clasificación.
        classify_prompt = self.prompts.load("graph_rag_classify").format(
            transcript=transcript, context=context
        )
        result = self.llm.complete_json(classify_prompt, schema=_CLASSIFY_SCHEMA)

        metadata: dict[str, Any] = {
            "variant": variant,
            "linked_entities": entities,
            "subgraph_nodes": list(sub.nodes()),
            "subgraph_edges": [
                (u, attrs.get("relation"), v) for u, v, attrs in sub.edges(data=True)
            ],
            "depth": self.depth,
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
                    prompt_name="entity_linking",
                    prompt_hash=self.prompts.version_info("entity_linking").short_hash(),
                    response=str(entities),
                ),
                RawLLMCall(
                    prompt_name="graph_rag_classify",
                    prompt_hash=self.prompts.version_info("graph_rag_classify").short_hash(),
                    response=str(result),
                ),
            ],
            safety=safety,
            cost_usd=self.llm.cost_tracker.total_usd,
            metadata=metadata,
        )
