"""Agentic GraphRAG: la arquitectura más compleja — loop con decisión y refinamiento.

Submódulos (cada uno testeable por separado):
1. _entity_linking          — multi-etapa: keywords → rapidfuzz → LLM semántico
2. _graph_retrieval         — BFS/DFS según strategy
3. _decision_evaluation     — self-consistency 3 votos + score ponderado
4. _refine_strategy         — 100% determinista, sin LLM (árbol de reglas fijo)
5. _answer_synthesis        — clasificación final con safety gate

Loop principal:
  strategy = default()
  context  = retrieve(entities, strategy)
  for i in range(max_iterations):
      decision = evaluate(transcript, context)
      if decision.action == "USE_CURRENT":
          break
      strategy = refine(strategy, decision)
      context  = retrieve(entities, strategy)
  # Fallback si max_iterations sin convergencia
  return synthesize(transcript, context, decision)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import networkx as nx
from rapidfuzz import fuzz, process

from src.architectures.base import DepressionDetector, Prediction, RawLLMCall
from src.llm_client import LLMClientLike
from src.prompt_registry import PromptRegistry
from src.safety.suicide_risk_gate import check_risk_signals_with_llm

# Schemas para llamadas estructuradas al LLM.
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

_DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sufficient": {"type": "boolean"},
        "semantic_relevance": {"type": "number", "minimum": 0, "maximum": 1},
        "coverage": {"type": "number", "minimum": 0, "maximum": 1},
        "density": {"type": "number", "minimum": 0, "maximum": 1},
        "missing": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["sufficient", "semantic_relevance", "coverage", "density"],
}

_LINK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "linked_entity_ids": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": ["linked_entity_ids"],
}


# --- Tipos de datos ----------------------------------------------------


@dataclass
class Strategy:
    """Estrategia de retrieval: tipo de búsqueda, profundidad, límite de nodos."""

    search_type: Literal["BFS", "DFS"] = "BFS"
    depth: int = 2
    node_limit: int = 30


@dataclass
class Decision:
    """Resultado del módulo de evaluación."""

    action: Literal["USE_CURRENT", "REFINE"]
    semantic_relevance: float
    coverage: float
    density: float
    missing: list[str] = field(default_factory=list)
    rationale: str = ""
    votes_yes: int = 0
    votes_no: int = 0

    @property
    def score(self) -> float:
        """Score ponderado heredado del paper de hepatología."""
        return 0.4 * self.semantic_relevance + 0.3 * self.coverage + 0.3 * self.density


# --- Submódulos --------------------------------------------------------


def _entity_linking(
    transcript: str, graph: nx.DiGraph, llm: LLMClientLike, prompts: PromptRegistry
) -> list[str]:
    """Multi-etapa: exact → fuzzy (rapidfuzz) → LLM semántico.

    Estrategia:
    1. Match exacto (case-insensitive) sobre nombres del KG.
    2. Match fuzzy con rapidfuzz.ratio >= 80 sobre palabras del transcript.
    3. Si todavía no hay matches, LLM semántico como respaldo final.
    """
    text = transcript.lower()
    text_words = [w for w in text.split() if len(w) >= 4]

    # Etapa 1: substring match (palabra del nombre aparece en el transcript).
    hits: set[str] = set()
    for nid, attrs in graph.nodes(data=True):
        name = str(attrs.get("name", nid)).lower()
        name_words = [w for w in name.split() if len(w) >= 4]
        if name_words and any(w in text for w in name_words):
            hits.add(nid)

    if hits:
        return sorted(hits)

    # Etapa 2: fuzzy match — comparamos cada palabra del transcript contra
    # los nombres del KG.
    node_names = {nid: str(attrs.get("name", nid)) for nid, attrs in graph.nodes(data=True)}
    for word in text_words:
        match = process.extractOne(
            word, list(node_names.values()), scorer=fuzz.ratio, score_cutoff=80
        )
        if match:
            matched_name, _, _ = match
            for nid, name in node_names.items():
                if name == matched_name:
                    hits.add(nid)
                    break

    if hits:
        return sorted(hits)

    # Etapa 3: LLM semántico.
    candidate_ids = list(graph.nodes())
    prompt = prompts.load("entity_linking").format(
        candidates=",".join(candidate_ids), transcript=transcript
    )
    result = llm.complete_json(prompt, schema=_LINK_SCHEMA)
    linked = result.get("linked_entity_ids", [])
    return sorted({eid for eid in linked if eid in graph})


def _graph_retrieval(graph: nx.DiGraph, seeds: list[str], strategy: Strategy) -> nx.DiGraph:
    """BFS o DFS hasta `strategy.depth`, capado a `strategy.node_limit` nodos."""
    if not seeds:
        return graph.subgraph([]).copy()
    visited: set[str] = set(seeds)

    def neighbors_fn(node: str) -> set[str]:
        return set(graph.successors(node)) | set(graph.predecessors(node))

    def expand(
        node: str,
        d: int,
        container: deque[tuple[str, int]] | list[tuple[str, int]],
    ) -> None:
        if d >= strategy.depth or len(visited) >= strategy.node_limit:
            return
        for nbr in neighbors_fn(node):
            if nbr in visited:
                continue
            if len(visited) >= strategy.node_limit:
                break
            visited.add(nbr)
            container.append((nbr, d + 1))

    if strategy.search_type == "BFS":
        container: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        while container:
            node, d = container.popleft()
            expand(node, d, container)
    else:
        container_list: list[tuple[str, int]] = [(s, 0) for s in seeds]
        while container_list:
            node, d = container_list.pop()
            expand(node, d, container_list)

    return graph.subgraph(visited).copy()


def _decision_evaluation(
    transcript: str, context: str, llm: LLMClientLike, prompts: PromptRegistry
) -> Decision:
    """Self-consistency: 3 votos del LLM; majority + score ponderado decide.

    Fórmula score = 0.4*semantic + 0.3*coverage + 0.3*density
    Umbral USE_CURRENT: score >= 0.7 AND mayoría de votos sufficient=True.
    """
    prompt_tmpl = prompts.load("decision_eval")
    votes_yes = 0
    votes_no = 0
    sem_sum = cov_sum = den_sum = 0.0
    last_rationale = ""
    last_missing: list[str] = []

    for _ in range(3):
        prompt = prompt_tmpl.format(transcript=transcript, context=context)
        result = llm.complete_json(prompt, schema=_DECISION_SCHEMA)
        sem = float(result.get("semantic_relevance", 0.0))
        cov = float(result.get("coverage", 0.0))
        den = float(result.get("density", 0.0))
        sufficient = bool(result.get("sufficient", False))
        sem_sum += sem
        cov_sum += cov
        den_sum += den
        if sufficient:
            votes_yes += 1
        else:
            votes_no += 1
        last_rationale = str(result.get("rationale", ""))
        last_missing = list(result.get("missing", []))

    sem_avg = sem_sum / 3
    cov_avg = cov_sum / 3
    den_avg = den_sum / 3
    score = 0.4 * sem_avg + 0.3 * cov_avg + 0.3 * den_avg
    action: Literal["USE_CURRENT", "REFINE"] = (
        "USE_CURRENT" if (score >= 0.7 and votes_yes >= 2) else "REFINE"
    )
    return Decision(
        action=action,
        semantic_relevance=sem_avg,
        coverage=cov_avg,
        density=den_avg,
        missing=last_missing,
        rationale=last_rationale,
        votes_yes=votes_yes,
        votes_no=votes_no,
    )


def _refine_strategy(strategy: Strategy, decision: Decision) -> Strategy:
    """100% determinista. NO llama al LLM.

    Reglas fijas:
    - coverage < 0.5 AND depth < 4 → aumentar depth en 1
    - semantic_relevance < 0.4 → cambiar BFS<->DFS
    - density < 0.4 → aumentar node_limit en 50%
    """
    new = Strategy(
        search_type=strategy.search_type,
        depth=strategy.depth,
        node_limit=strategy.node_limit,
    )
    if decision.coverage < 0.5 and new.depth < 4:
        new.depth += 1
    if decision.semantic_relevance < 0.4:
        new.search_type = "DFS" if new.search_type == "BFS" else "BFS"
    if decision.density < 0.4:
        new.node_limit = int(new.node_limit * 1.5) + 5
    return new


def _subgraph_to_text(sub: nx.DiGraph) -> str:
    """Serializa subgrafo a texto plano (mismo formato que graph_rag_basic)."""
    lines = ["Entities:"]
    for nid, attrs in sub.nodes(data=True):
        lines.append(f"  - {nid} ({attrs.get('type', 'UNKNOWN')}): {attrs.get('name', nid)}")
    lines.append("Relations:")
    for src, tgt, attrs in sub.edges(data=True):
        lines.append(f"  - {src} --[{attrs.get('relation', 'RELATED_TO')}]--> {tgt}")
    return "\n".join(lines)


def _answer_synthesis(
    transcript: str,
    context: str,
    decision: Decision,
    llm: LLMClientLike,
    prompts: PromptRegistry,
) -> dict[str, Any]:
    """Síntesis final con prompt answer_synthesis.txt."""
    prompt = prompts.load("answer_synthesis").format(
        transcript=transcript,
        context=context,
        decision=str(
            {
                "action": decision.action,
                "score": decision.score,
                "semantic_relevance": decision.semantic_relevance,
                "coverage": decision.coverage,
                "density": decision.density,
                "votes": f"{decision.votes_yes}/{decision.votes_yes + decision.votes_no}",
            }
        ),
    )
    return llm.complete_json(prompt, schema=_CLASSIFY_SCHEMA)


# --- Detector ---------------------------------------------------------


class AgenticGraphRagDetector(DepressionDetector):
    name = "agentic_graph_rag"

    def __init__(
        self,
        kg_path: Path,
        llm: LLMClientLike,
        prompts: PromptRegistry | None = None,
        max_iterations: int = 3,
    ) -> None:
        if not kg_path.exists():
            raise FileNotFoundError(
                f"KG no encontrado en {kg_path}. Ejecuta: python -m knowledge_graph.build_graph"
            )
        self.graph = nx.read_gml(kg_path)
        self.llm = llm
        self.prompts = prompts or PromptRegistry()
        self.max_iterations = max_iterations
        # Pre-cargar todos los prompts.
        for name in (
            "risk_gate",
            "entity_linking",
            "decision_eval",
            "answer_synthesis",
        ):
            self.prompts.load(name)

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

        # 2. Entity linking (una sola vez — la estrategia itera sobre el MISMO seeds).
        entities = _entity_linking(transcript, self.graph, self.llm, self.prompts)

        # 3. Loop principal: retrieval + decision + refine.
        strategy = Strategy()
        context = (
            _subgraph_to_text(_graph_retrieval(self.graph, entities, strategy))
            if entities
            else "(no entities linked)"
        )
        decision = Decision(
            action="REFINE",
            semantic_relevance=0.0,
            coverage=0.0,
            density=0.0,
            rationale="initial",
        )

        iterations_used = 0
        for i in range(self.max_iterations):
            iterations_used = i + 1
            decision = _decision_evaluation(transcript, context, self.llm, self.prompts)
            if decision.action == "USE_CURRENT":
                break
            strategy = _refine_strategy(strategy, decision)
            sub = _graph_retrieval(self.graph, entities, strategy)
            context = _subgraph_to_text(sub) if sub.number_of_edges() > 0 else context

        # 4. Síntesis final.
        result = _answer_synthesis(transcript, context, decision, self.llm, self.prompts)

        metadata: dict[str, Any] = {
            "variant": variant,
            "linked_entities": entities,
            "iterations_used": iterations_used,
            "final_strategy": {
                "search_type": strategy.search_type,
                "depth": strategy.depth,
                "node_limit": strategy.node_limit,
            },
            "final_decision": {
                "action": decision.action,
                "score": decision.score,
                "semantic_relevance": decision.semantic_relevance,
                "coverage": decision.coverage,
                "density": decision.density,
                "votes_yes": decision.votes_yes,
                "votes_no": decision.votes_no,
            },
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
                    prompt_name="decision_eval",
                    prompt_hash=self.prompts.version_info("decision_eval").short_hash(),
                    response=str(decision.rationale),
                ),
                RawLLMCall(
                    prompt_name="answer_synthesis",
                    prompt_hash=self.prompts.version_info("answer_synthesis").short_hash(),
                    response=str(result),
                ),
            ],
            safety=safety,
            cost_usd=self.llm.cost_tracker.total_usd,
            metadata=metadata,
        )
