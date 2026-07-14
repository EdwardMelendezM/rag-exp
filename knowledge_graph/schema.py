"""Esquema del knowledge graph de depresión, como código.

Define las entidades y relaciones permitidas. Se usa en:
- build_graph.py para validar que cada nodo/arista cumple el esquema
- tests/test_graph_integrity.py para verificar el grafo cargado

Heredado del plan original (sección 3.1) con Disorder añadido como entidad
raíz — las relaciones HAS_SYMPTOM, REQUIRES_CRITERIA, etc. apuntan desde
Disorder, así que tiene que ser un tipo de entidad explícito.
"""

from __future__ import annotations

from typing import Final

# Tipos de entidad permitidos en el KG.
ENTITY_TYPES: Final[frozenset[str]] = frozenset(
    {
        "Disorder",
        "Symptom",
        "Severity_Level",
        "Risk_Factor",
        "Comorbidity",
        "Criteria",
        "Screening_Instrument",
    }
)

# Relaciones: nombre -> (tipo_origen, tipo_destino). El KG no debe tener
# aristas cuyo (source_type, target_type) no esté aquí.
RELATION_TYPES: Final[dict[str, tuple[str, str]]] = {
    "HAS_SYMPTOM": ("Disorder", "Symptom"),
    "INDICATES_SEVERITY": ("Symptom", "Severity_Level"),
    "REQUIRES_CRITERIA": ("Disorder", "Criteria"),
    "ASSOCIATED_WITH": ("Disorder", "Comorbidity"),
    "INCREASES_RISK": ("Risk_Factor", "Disorder"),
    "ASSESSED_BY": ("Disorder", "Screening_Instrument"),
}


def relation_endpoints(relation: str) -> tuple[str, str]:
    """Devuelve (source_type, target_type) de una relación. Lanza si no existe."""
    try:
        return RELATION_TYPES[relation]
    except KeyError as exc:
        raise ValueError(
            f"Relación desconocida: {relation!r}. Permitidas: {list(RELATION_TYPES)}"
        ) from exc
