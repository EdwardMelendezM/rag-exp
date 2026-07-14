"""Tests de integridad del knowledge graph de depresión.

Cubre:
- El grafo serializado existe y se puede cargar
- No hay nodos huérfanos (sin aristas incidentes)
- Cada arista cumple el esquema (source_type, relation, target_type)
- El grafo coincide 1:1 con los CSVs (mismos ids y aristas)
"""

from __future__ import annotations

import csv
from pathlib import Path

import networkx as nx
import pytest
from knowledge_graph.build_graph import build_depression_kg
from knowledge_graph.schema import ENTITY_TYPES, RELATION_TYPES
from src.utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTITIES_CSV = REPO_ROOT / "knowledge_graph" / "mock_entities.csv"
RELATIONS_CSV = REPO_ROOT / "knowledge_graph" / "mock_relations.csv"


@pytest.fixture(scope="module")
def graph() -> nx.DiGraph:
    """Construye el KG en memoria para los tests."""
    return build_depression_kg(ENTITIES_CSV, RELATIONS_CSV)


@pytest.fixture(scope="module")
def csv_entities() -> dict[str, dict[str, str]]:
    """Lee el CSV de entidades como dict {id: {type, name}}."""
    with ENTITIES_CSV.open(encoding="utf-8") as fh:
        return {row["id"]: {"type": row["type"], "name": row["name"]} for row in csv.DictReader(fh)}


@pytest.fixture(scope="module")
def csv_relations() -> list[tuple[str, str, str]]:
    """Lee el CSV de relaciones como lista de tuplas."""
    with RELATIONS_CSV.open(encoding="utf-8") as fh:
        return [(row["source"], row["relation"], row["target"]) for row in csv.DictReader(fh)]


def test_graph_has_expected_size(graph: nx.DiGraph) -> None:
    """30 entidades (1 Disorder + 8 Symptom + 3 Severity + 5 RiskFactor +
    4 Comorbidity + 5 Criteria + 4 Instrument), 34 relaciones."""
    assert graph.number_of_nodes() == 30
    assert graph.number_of_edges() == 34


def test_graph_serialization_roundtrip(graph: nx.DiGraph) -> None:
    """El grafo se serializa a GML y se puede recargar."""
    cfg = load_config()
    out_path = Path(cfg["paths"]["kg_store"])
    assert out_path.exists(), f"KG no persistido en {out_path}"
    loaded = nx.read_gml(out_path)
    assert loaded.number_of_nodes() == graph.number_of_nodes()
    assert loaded.number_of_edges() == graph.number_of_edges()


def test_no_orphan_nodes(graph: nx.DiGraph) -> None:
    """Ningún nodo sin aristas incidentes (entrantes o salientes).

    Excepción permitida: nodos que sean la raíz semántica del grafo
    (Disorder central). Pero en este KG MDD tiene tanto HAS_SYMPTOM
    salientes como INCREASES_RISK entrantes, así que NO debe ser huérfano.
    """
    orphans = [n for n in graph.nodes() if graph.degree(n) == 0]
    assert not orphans, f"Nodos huérfanos: {orphans}"


def test_all_entities_match_csv(graph: nx.DiGraph, csv_entities: dict[str, dict[str, str]]) -> None:
    """El grafo contiene exactamente los mismos ids y tipos que el CSV."""
    assert set(graph.nodes()) == set(csv_entities.keys())
    for nid, attrs in graph.nodes(data=True):
        assert attrs["type"] == csv_entities[nid]["type"], (
            f"Tipo de {nid}: grafo={attrs['type']}, csv={csv_entities[nid]['type']}"
        )


def test_all_relations_match_csv(
    graph: nx.DiGraph, csv_relations: list[tuple[str, str, str]]
) -> None:
    """El grafo contiene exactamente las mismas aristas (source, relation, target)."""
    graph_edges = {(u, attrs["relation"], v) for u, v, attrs in graph.edges(data=True)}
    csv_edges = set(csv_relations)
    assert graph_edges == csv_edges


def test_all_entity_types_are_allowed(graph: nx.DiGraph) -> None:
    """Cada nodo tiene un tipo dentro del esquema."""
    bad = [
        (n, attrs.get("type"))
        for n, attrs in graph.nodes(data=True)
        if attrs.get("type") not in ENTITY_TYPES
    ]
    assert not bad, f"Tipos fuera del esquema: {bad}"


def test_all_relations_match_schema(graph: nx.DiGraph) -> None:
    """Cada arista cumple (source_type, relation, target_type) del esquema."""
    bad: list[str] = []
    for u, v, attrs in graph.edges(data=True):
        rel = attrs.get("relation")
        if rel not in RELATION_TYPES:
            bad.append(f"{u}-[{rel}]->{v}: relación no permitida")
            continue
        expected_src, expected_tgt = RELATION_TYPES[rel]
        actual_src = graph.nodes[u].get("type")
        actual_tgt = graph.nodes[v].get("type")
        if actual_src != expected_src:
            bad.append(f"{u}-[{rel}]->{v}: source_type={actual_src}, esperado={expected_src}")
        if actual_tgt != expected_tgt:
            bad.append(f"{u}-[{rel}]->{v}: target_type={actual_tgt}, esperado={expected_tgt}")
    assert not bad, "Aristas fuera del esquema:\n  " + "\n  ".join(bad)


def test_relations_cover_all_six_types(graph: nx.DiGraph) -> None:
    """El KG mock debe ejercitar los 6 tipos de relación del esquema."""
    present = {attrs["relation"] for _, _, attrs in graph.edges(data=True)}
    expected = set(RELATION_TYPES.keys())
    assert present == expected, f"Faltan: {expected - present}, extra: {present - expected}"


def test_each_relation_has_at_least_one_edge(graph: nx.DiGraph) -> None:
    """Ninguna relación del esquema se queda sin aristas en el mock."""
    counts: dict[str, int] = {r: 0 for r in RELATION_TYPES}
    for _, _, attrs in graph.edges(data=True):
        counts[attrs["relation"]] += 1
    dead = [r for r, n in counts.items() if n == 0]
    assert not dead, f"Relaciones sin aristas: {dead}"


def test_disorder_node_is_central_hub(graph: nx.DiGraph) -> None:
    """MDD debe ser el nodo más conectado (raíz semántica del KG)."""
    if "MDD" not in graph:
        pytest.skip("MDD no está en el grafo")
    degrees = sorted(graph.degree(), key=lambda x: x[1], reverse=True)
    top_node, top_degree = degrees[0]
    assert top_node == "MDD", f"Nodo más conectado: {top_node} (deg={top_degree})"
    # 8 HAS_SYMPTOM + 5 REQUIRES_CRITERIA + 4 ASSOCIATED_WITH + 4 ASSESSED_BY
    # = 21 aristas salientes; 5 INCREASES_RISK entrantes = 26 en total.
    assert top_degree >= 20, f"MDD solo tiene {top_degree} conexiones"
