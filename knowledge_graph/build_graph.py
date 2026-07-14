"""Construye el KG de depresión desde CSVs y lo serializa a GML.

Uso:
    python -m knowledge_graph.build_graph

El grafo se persiste en knowledge_graph/graph_store/depression_kg.gml
(según config/base.yaml → paths.kg_store) y se imprime un resumen.
"""

from __future__ import annotations

import csv
from pathlib import Path

import networkx as nx
from src.utils.config import load_config

from knowledge_graph.schema import ENTITY_TYPES, relation_endpoints


class GraphBuildError(ValueError):
    """Errores de validación durante la construcción del KG."""


def load_entities(path: Path) -> dict[str, dict[str, str]]:
    """Lee el CSV de entidades y devuelve {id: {type, name}}."""
    entities: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["type"] not in ENTITY_TYPES:
                raise GraphBuildError(
                    f"Tipo de entidad inválido {row['type']!r} en id={row['id']!r}"
                )
            entities[row["id"]] = {"type": row["type"], "name": row["name"]}
    return entities


def load_relations(path: Path) -> list[tuple[str, str, str]]:
    """Lee el CSV de relaciones y devuelve [(source, relation, target), ...]."""
    relations: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            relations.append((row["source"], row["relation"], row["target"]))
    return relations


def build_depression_kg(entities_csv: Path, relations_csv: Path) -> nx.DiGraph:
    """Construye un nx.DiGraph validado contra el esquema.

    - Cada nodo lleva atributos `type` y `name`.
    - Cada arista lleva el nombre de la relación como atributo `relation`.
    - Se valida que cada arista cumple (source_type, relation, target_type).
    - Se rechazan aristas que referencien ids inexistentes.
    """
    entities = load_entities(entities_csv)
    relations = load_relations(relations_csv)

    g: nx.DiGraph = nx.DiGraph()
    for eid, attrs in entities.items():
        g.add_node(eid, **attrs)

    for src, relation, tgt in relations:
        if src not in entities:
            raise GraphBuildError(f"Relación referencia nodo inexistente: {src!r}")
        if tgt not in entities:
            raise GraphBuildError(f"Relación referencia nodo inexistente: {tgt!r}")
        src_type, tgt_type = relation_endpoints(relation)
        if entities[src]["type"] != src_type:
            raise GraphBuildError(
                f"Arista {src}-[{relation}]->{tgt}: source debe ser {src_type}, "
                f"es {entities[src]['type']}"
            )
        if entities[tgt]["type"] != tgt_type:
            raise GraphBuildError(
                f"Arista {src}-[{relation}]->{tgt}: target debe ser {tgt_type}, "
                f"es {entities[tgt]['type']}"
            )
        g.add_edge(src, tgt, relation=relation)

    return g


def serialize(g: nx.DiGraph, path: Path) -> None:
    """Guarda el grafo a GML. Crea el directorio padre si hace falta."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_gml(g, path)


def summarize(g: nx.DiGraph) -> str:
    """Devuelve un resumen textual del grafo (nodos por tipo + aristas)."""
    by_type: dict[str, int] = {}
    for _, attrs in g.nodes(data=True):
        t = attrs.get("type", "UNKNOWN")
        by_type[t] = by_type.get(t, 0) + 1
    rels: dict[str, int] = {}
    for _, _, attrs in g.edges(data=True):
        r = attrs.get("relation", "UNKNOWN")
        rels[r] = rels.get(r, 0) + 1
    lines = [f"  nodos: {g.number_of_nodes()}", "  por tipo:"]
    for t, n in sorted(by_type.items()):
        lines.append(f"    {t}: {n}")
    lines.append(f"  aristas: {g.number_of_edges()}")
    lines.append("  por relación:")
    for r, n in sorted(rels.items()):
        lines.append(f"    {r}: {n}")
    return "\n".join(lines)


def main() -> None:
    cfg = load_config()
    # Rutas relativas al repo root (este archivo vive en knowledge_graph/).
    repo_root = Path(__file__).resolve().parents[1]
    entities_csv = repo_root / "knowledge_graph" / "mock_entities.csv"
    relations_csv = repo_root / "knowledge_graph" / "mock_relations.csv"
    out_path = Path(cfg["paths"]["kg_store"])

    g = build_depression_kg(entities_csv, relations_csv)
    serialize(g, out_path)
    print(f"KG construido: {g.number_of_nodes()} nodos, {g.number_of_edges()} aristas")
    print(summarize(g))
    print(f"\nGuardado en {out_path}")


if __name__ == "__main__":
    main()
