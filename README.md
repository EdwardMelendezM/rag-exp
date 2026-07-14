# rag-exp

Comparativa de arquitecturas RAG / Self-RAG / GraphRAG / Agentic GraphRAG para detección
de depresión (PHQ-8) sobre el dataset DAIC-WOZ.

## Quickstart

```bash
make install              # instala deps en .venv
cp .env.example .env      # opcional, solo si vas a llamar a la API real
make test                 # corre la suite (sin red)
make run-pilot            # smoke test con LLM fake sobre 2 sesiones mock
```

## Estructura

- `src/llm_client.py` — única puerta al LLM (Anthropic Claude).
- `src/architectures/` — las 5 arquitecturas comparadas (RAG vector, Self-RAG-inspired,
  GraphRAG básico, Agentic GraphRAG, zero-shot baseline). Todas implementan la
  interfaz en `base.py` (`DepressionDetector.predict`).
- `src/safety/suicide_risk_gate.py` — gate transversal, corre antes de clasificar.
- `knowledge_graph/` — grafo NetworkX (Capa 1 validada con psicología).
- `evaluation/` — métricas, RAGAS, app de revisión ciega (Streamlit).
- `data/mock/` — 15 sesiones sintéticas para desarrollo sin DUA.
- `config/prompts/v1/` — prompts versionados con hash para reproducibilidad.

## Comandos principales

| Comando | Propósito |
|---|---|
| `make install` | Instala todo en `.venv` |
| `make lint` | Ruff check |
| `make format` | Ruff format |
| `make typecheck` | Mypy |
| `make test` | Pytest con cobertura |
| `make run-pilot` | 1 arquitectura × 1 fold × 2 sesiones con LLM fake |
| `make run-matrix` | Matriz 5 archs × 2 variants × 5 folds |
| `streamlit run evaluation/blind_review_app/app.py` | App de revisión ciega |

## Disclaimer

El gate de seguridad (`src/safety/suicide_risk_gate.py`) es un artefacto de
investigación para evaluación académica. **No es una herramienta clínica
validada.** Despliegues reales requieren aprobación ética y validación clínica.

## Documentación

- `docs/implementacion_tecnica_propuesta_a.md` — plan técnico original.
- `docs/decisions/` — ADRs (Architecture Decision Records).

## Licencia

MIT.