"""Smoke test: el paquete y submódulos públicos son importables.

Garantiza que el layout funciona antes de añadir lógica real.
"""

from __future__ import annotations

import evaluation
import knowledge_graph
import rag_exp
import src


def test_rag_exp_package_metadata() -> None:
    """El paquete raíz expone su versión y se puede importar."""
    assert rag_exp.__version__ == "0.1.0"


def test_src_namespace_accessible() -> None:
    """El paquete src (donde vive la lógica principal) es importable."""
    assert src.__name__ == "src"


def test_knowledge_graph_and_evaluation_accessible() -> None:
    """Los paquetes hermanos también son importables."""
    assert knowledge_graph.__name__ == "knowledge_graph"
    assert evaluation.__name__ == "evaluation"
