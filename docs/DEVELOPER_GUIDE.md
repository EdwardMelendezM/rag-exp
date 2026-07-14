# Developer Guide — rag-exp

> Audience: developers who will extend or maintain this codebase.
> Goal: 5-minute orientation, then jump into any module without grep archaeology.

---

## 1. Big picture

The repo compares **five depression-detection architectures** (one baseline + four RAG variants) on **DAIC-WOZ** clinical interviews. Everything is wired so the same `DepressionDetector` interface produces comparable output, and the same `pipeline_runner` drives all five.

```
            ┌──────────────────────────────────────────────┐
            │  scripts/generate_mock_data.py              │   data/mock/
            │  scripts/generate_splits.py                 │   data/splits/
            └────────────────┬─────────────────────────────┘
                             │ sessions.json, fold_*.json
                             ▼
┌─────────────────────────────────────────────────────────────┐
│  src/pipeline_runner.py  (CLI: --arch, --fold, --matrix)   │
│  ────────────────────────────────────────────────────────   │
│  loads fold → builds detector → calls predict() → JSON    │
└────────────┬─────────────────────────────────────┬──────────┘
             │                                     │
             ▼                                     ▼
   ┌──────────────────────┐            ┌──────────────────────┐
   │  5 architectures     │            │  src/llm_client.py   │
   │  (all inherit        │  predict() │  + safety gate,      │
   │   base.Depression-   │ ────────►  │  + prompt registry,  │
   │   Detector)          │            │  + call logger,      │
   └──────────────────────┘            │  + cost tracker      │
                                       └──────────┬───────────┘
                                                  │
                                                  ▼
                                       ┌──────────────────────┐
                                       │  config/base.yaml    │
                                       │  config/prompts/v1/  │
                                       └──────────────────────┘
```

**Key invariant:** every architecture implements `predict(transcript, variant, participant_id) → Prediction`. The runner never imports an architecture's internals — only `DepressionDetector`.

---

## 2. Where things live (directory map)

```
rag-exp/
├── pyproject.toml                  ← deps, ruff/mypy/pytest config, project metadata
├── .python-version                 ← pyenv hint (3.10)
├── Makefile                        ← install / lint / typecheck / test / run-pilot / run-matrix
├── README.md                       ← quickstart (this file goes deeper)
├── .env.example                    ← template for ANTHROPIC_API_KEY, ANTHROPIC_MODEL, COST_CAP_USD
├── .gitignore                      ← excludes data/raw/, .env, .venv/, results/raw/
├── .pre-commit-config.yaml         ← ruff format/check, mypy, trailing whitespace
│
├── config/                         ← SINGLE SOURCE OF TRUTH for runtime config
│   ├── base.yaml                   ← all settings (model, prices, paths, safety keywords, seed)
│   └── prompts/
│       └── v1/                     ← versioned prompt templates (.txt, hashed at load)
│           ├── classify.txt
│           ├── risk_gate.txt
│           ├── entity_linking.txt
│           ├── decision_eval.txt
│           ├── answer_synthesis.txt
│           ├── graph_rag_classify.txt
│           ├── self_rag_retrieve_decision.txt
│           ├── self_rag_relevance.txt
│           └── self_rag_critique.txt
│
├── data/
│   ├── raw/                        ← DAIC-WOZ (gitignored — never committed; needs DUA)
│   ├── mock/sessions.json          ← 16 synthetic sessions (9 neg + 6 pos + 409 fix case)
│   ├── splits/fold_{0..4}.json     ← stratified 5-fold split, seed=42
│   └── processed/                  ← output of ingest (currently empty)
│
├── knowledge_graph/                ← Depression KG, built from CSVs
│   ├── schema.py                   ← ENTITIES, RELATION_TYPES (validated at build time)
│   ├── mock_entities.csv           ← 30 entities (MDD + symptoms + criteria + ...)
│   ├── mock_relations.csv          ← 34 edges across 6 relation types
│   ├── build_graph.py              ← CSV → nx.DiGraph → .gml + integrity tests
│   └── graph_store/depression_kg.gml
│
├── src/                            ← main code
│   ├── llm_client.py               ← LLMClient (Anthropic) + FakeLLMClient (tests)
│   ├── prompt_registry.py          ← versioned prompts with SHA256 hash + freeze()
│   ├── call_logger.py              ← JSONL append-only LLM call log
│   ├── cost_tracker.py             ← USD accumulator + cap enforcement
│   ├── embeddings.py               ← sentence-transformers wrapper + FakeEmbedder
│   ├── architectures/              ← the 5 detectors
│   ├── safety/suicide_risk_gate.py ← 2-tier (keywords + LLM fallback) gate
│   ├── data/loader.py              ← mock/real session adapter
│   ├── utils/config.py             ← load_config() with Path resolution + lru_cache
│   └── pipeline_runner.py          ← CLI: run_one(), run_matrix(), --resume/--dry-run
│
├── evaluation/                     ← metrics + blind review UI
│   ├── quantitative.py             ← compute_metrics, mcnemar_test, bootstrap_ci
│   ├── explainability_signals.py   ← count quotes/criteria, has_stepwise
│   ├── ragas_eval.py               ← scaffold for RAGAS (optional dep)
│   ├── build_manifest.py           ← aggregates results/*.json → results/manifest.json
│   └── blind_review_app/
│       ├── app.py                  ← Streamlit UI
│       ├── randomization.py        ← BlindRandomizer (seed → A/B/C/D mapping)
│       └── rubric.yaml             ← 5 Likert criteria for psychology review
│
├── scripts/
│   ├── generate_mock_data.py       ← writes data/mock/sessions.json
│   ├── generate_splits.py          ← writes data/splits/fold_*.json
│   └── run_matrix.sh               ← wrapper around `pipeline_runner --matrix`
│
├── tests/                          ← pytest suite (137 tests as of last sprint)
│   ├── conftest.py                 ← shared fixtures (fake_llm, tmp_results_dir)
│   ├── test_data_pipeline.py       ← mock data + splits integrity
│   ├── test_graph_integrity.py     ← KG schema + orphan checks
│   ├── test_llm_client.py          ← LLMClient/CostTracker/CallLogger
│   ├── test_prompt_registry.py     ← hash stability + freeze()
│   ├── test_risk_gate.py           ← keyword match + LLM fallback
│   ├── test_pipeline_e2e.py        ← runner with FakeLLMClient end-to-end
│   ├── test_graph_rag_basic.py     ← entity linking + subgraph expansion
│   ├── test_agentic_graph_rag.py   ← per-submodule unit tests
│   ├── test_self_rag_inspired.py   ← retrieve-yes/no flow + critique
│   ├── test_evaluation.py          ← F1/McNemar/bootstrap + explainability + manifest
│   └── test_blind_review_app.py    ← randomization + mapping persistence
│
├── docs/
│   ├── implementacion_tecnica_propuesta_a.md   ← original thesis proposal (Spanish)
│   ├── DEVELOPER_GUIDE.md                      ← this file
│   └── decisions/                              ← ADRs (architecture decision records)
│       └── 0002-self-rag-is-prompt-inspired.md
│
└── results/                        ← runtime output (gitignored)
    ├── raw/llm_calls.jsonl         ← per-call log (timestamps, tokens, cost)
    ├── safety/                     ← sessions flagged by risk gate
    └── manifest.json               ← aggregated metrics per arch × variant × fold
```

---

## 3. The contract — `DepressionDetector`

Every architecture inherits from `src/architectures/base.py:DepressionDetector`:

```python
from src.architectures.base import DepressionDetector, Prediction

class MyDetector(DepressionDetector):
    name = "my_detector"

    def predict(
        self,
        transcript: str,
        variant: str = "T",
        participant_id: int | None = None,
    ) -> Prediction:
        # 1. Call check_risk_signals_with_llm(transcript, self.llm, risk_prompt)
        # 2. Do retrieval / classification
        # 3. Return Prediction(participant_id, variant, phq8_binary_pred,
        #                     rationale, evidence_quotes, criteria_cited,
        #                     confidence, raw_llm_calls, safety, cost_usd, metadata)
        ...
```

**Mandatory order** inside `predict()`:
1. Risk gate (safety) — first. Tests in `test_pipeline_e2e.py::test_zero_shot_safety_runs_first` verify this.
2. Retrieval (whatever flavor).
3. LLM classification.
4. Package into `Prediction`.

**Pre-load all prompts** in `__init__` so `version_info()` always works (see `src/architectures/graph_rag_basic.py` for the pattern).

---

## 4. Config — single point of truth

`config/base.yaml` is the only place to change:
- LLM model / temperature / max_tokens / top_k / timeout / retries
- Embedding model + cache path
- USD pricing per 1k tokens (used by `CostTracker`)
- Safety keywords + escalation threshold
- Prompt registry version (`v1` is current)
- Global seed (42)
- Cost cap per run
- Paths (all resolved to absolute Paths by `src/utils/config.py:load_config`)

**Override at runtime:**
- Per-run via env vars: `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, `COST_CAP_USD`, `RESULTS_DIR`.
- Per-run via CLI flags: `--cost-cap 1.50`, `--dry-run`, `--resume`, `--matrix`.
- NEVER hardcode paths or model names inside an architecture — always read via `load_config()`.

---

## 5. How to add a new architecture

Step by step:

1. **Create** `src/architectures/my_detector.py`:
   ```python
   from src.architectures.base import DepressionDetector, Prediction, RawLLMCall
   from src.llm_client import LLMClientLike
   from src.prompt_registry import PromptRegistry
   from src.safety.suicide_risk_gate import check_risk_signals_with_llm

   class MyDetector(DepressionDetector):
       name = "my_detector"

       def __init__(self, llm, prompts=None, **kwargs):
           self.llm = llm
           self.prompts = prompts or PromptRegistry()
           for p in ("risk_gate", "classify", "..."):
               self.prompts.load(p)

       def predict(self, transcript, variant="T", participant_id=None):
           pid = participant_id or 0
           safety = check_risk_signals_with_llm(
               transcript, self.llm,
               self.prompts.load("risk_gate").format(transcript=transcript),
           )
           # ... your logic ...
           return Prediction(
               participant_id=pid, variant=variant,
               phq8_binary_pred=..., rationale=..., evidence_quotes=...,
               criteria_cited=..., confidence=...,
               raw_llm_calls=[RawLLMCall(prompt_name="...", prompt_hash="...", response="...")],
               safety=safety, cost_usd=self.llm.cost_tracker.total_usd,
               metadata={"variant": variant, ...},
           )
   ```

2. **Register** in `src/pipeline_runner.py`:
   ```python
   def _build_my_detector(llm, prompts, kg_path, embedder):
       return MyDetector(llm=llm, prompts=prompts)

   REGISTRY["my_detector"] = _build_my_detector
   ```

3. **Add prompts** to `config/prompts/v1/` (one `.txt` per LLM call).

4. **Test** in `tests/test_my_detector.py` using `FakeLLMClient` (defined in `src/llm_client.py`). Markers for prompts must be unique substrings — see `tests/conftest.py` for examples.

5. **Run matrix** to populate `results/my_detector_*.json`, then `make build-manifest` (or `python -m evaluation.build_manifest`).

---

## 6. Data flow for one experiment

```
make run-pilot
└─▶ src/pipeline_runner.py --arch rag_vector --variant T --fold 0 --limit 2 --dry-run
    │
    ├─▶ load_config()                      → dict from config/base.yaml
    ├─▶ load_fold(0)                        → reads data/splits/fold_0.json
    ├─▶ load_all_sessions()                → reads data/mock/sessions.json
    ├─▶ FakeLLMClient(...)                  ← if --dry-run; else LLMClient(anthropic.Anthropic)
    ├─▶ RagVectorDetector(...)
    │     └─▶ __init__: load KG, embed docs (one-shot)
    │
    └─▶ for each session in fold:
        pred = detector.predict(transcript, variant, pid)
        │
        ├─▶ PromptRegistry.load("risk_gate")    → returns template text
        ├─▶ check_risk_signals_with_llm(...)
        │     └─▶ LLMClient.complete_json(prompt, schema)  → SafetyAssessment
        │
        ├─▶ cosine_top_k(query, doc_vectors, 5)              → context docs
        ├─▶ PromptRegistry.load("classify").format(...)
        ├─▶ LLMClient.complete_json(prompt, schema)          → dict {phq8_binary_pred, ...}
        │
        └─▶ Prediction(participant_id, variant, phq8_binary_pred, ...)
              └─▶ to_dict() → saved to results/rag_vector_T_fold0.json
```

Each call writes a line to `results/raw/llm_calls.jsonl` (timestamp, tokens, cost, latency, success/error).

---

## 7. Testing conventions

- **No network in tests.** Use `FakeLLMClient` (defined in `src/llm_client.py`) and `FakeEmbedder` (in `src/embeddings.py`).
- **LLM markers** are unique substrings from the prompt content. Define them as constants in `tests/conftest.py` so they're reused across tests.
- **Fixtures** live in `tests/conftest.py`. Common: `fake_llm`, `tmp_results_dir`, `kg` (loads the real KG from disk).
- **Each submodule gets its own test file**: `test_agentic_graph_rag.py` covers `_entity_linking`, `_graph_retrieval`, `_decision_evaluation`, `_refine_strategy`, and the end-to-end `predict()`.
- **Determinism tests** verify reproducibility: same seed → same folds, same labels, same hash for prompts.

Run everything:
```bash
make test              # full suite with coverage
make test-fast         # no coverage, faster
pytest tests/test_X.py # one file
pytest -k "name_substr" # one test
```

---

## 8. Common pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `LookupError: Prompt 'x' v1 no se ha cargado` | `version_info()` called before `load()` | Pre-load all prompts in `__init__` |
| `KeyError: Modelo 'gpt-X' sin precio configurado` | `CostTracker.add()` called with a model not in `config/base.yaml → pricing` | Add the model or use the configured one |
| `FileNotFoundError: KG no encontrado` | `build_graph.py` not run | `python -m knowledge_graph.build_graph` |
| `LookupError: Participante X no está en ...` | `generate_mock_data.py` not run | `python scripts/generate_mock_data.py` |
| `RuntimeError: Prompt 'X' cambió después de freeze()` | Prompt file edited mid-run | Revert or `PromptRegistry.clear_cache()` + bump version |
| Ruff `ANN401 typing.Any disallowed` | Used `Any` in a public signature | Use a `TypeAlias` or specific union |
| Mypy `Returning Any from function` | `json.loads()` without explicit cast | `result: dict[str, Any] = json.loads(...)` |
| `ImportError: ragas no está instalado` | Tried to use `evaluation/ragas_eval.py` without the `[eval]` extra | `pip install -e ".[eval]"` |

---

## 9. Sprint-by-sprint summary (where to find what)

| Concern | File(s) | Sprint |
|---|---|---|
| Project setup / tooling | `pyproject.toml`, `Makefile`, `.pre-commit-config.yaml`, `.env.example`, `.gitignore`, `.python-version` | 0 |
| Mock data + splits | `data/mock/sessions.json`, `data/splits/fold_*.json`, `scripts/generate_mock_data.py`, `scripts/generate_splits.py`, `src/data/loader.py`, `src/utils/config.py` | 1 |
| Knowledge graph | `knowledge_graph/schema.py`, `knowledge_graph/build_graph.py`, `knowledge_graph/mock_*.csv`, `knowledge_graph/graph_store/depression_kg.gml` | 2 |
| LLM client + shared infra | `src/llm_client.py`, `src/prompt_registry.py`, `src/call_logger.py`, `src/cost_tracker.py`, `src/embeddings.py`, `src/safety/suicide_risk_gate.py`, `src/architectures/base.py`, `config/prompts/v1/*.txt` | 3 |
| Pipeline + first 2 architectures | `src/pipeline_runner.py`, `src/architectures/rag_vector.py`, `src/architectures/zero_shot_baseline.py` | 4 |
| GraphRAG basic | `src/architectures/graph_rag_basic.py`, `config/prompts/v1/graph_rag_classify.txt` | 5 |
| Agentic GraphRAG | `src/architectures/agentic_graph_rag.py` (5 submodules: linking, retrieval, decision, refine, synthesis) | 6 |
| Self-RAG-inspired | `src/architectures/self_rag_inspired.py`, `config/prompts/v1/self_rag_*.txt`, `docs/decisions/0002-self-rag-is-prompt-inspired.md` | 7 |
| Evaluation harness | `evaluation/quantitative.py`, `evaluation/explainability_signals.py`, `evaluation/ragas_eval.py`, `evaluation/build_manifest.py`, `scripts/run_matrix.sh` | 8 |
| Blind review | `evaluation/blind_review_app/app.py`, `evaluation/blind_review_app/randomization.py`, `evaluation/blind_review_app/rubric.yaml` | 9 |

---

## 10. Reading the original plan

The original technical proposal is preserved verbatim at `docs/implementacion_tecnica_propuesta_a.md` (Spanish). The improved plan (this repo's design rationale) was tracked during planning in `/Users/edward/.claude/plans/analyze-and-improve-the-woolly-zephyr.md` — not committed to the repo since it's a planning artifact, not source.

When the two diverge (and they do — see the 14 improvements applied), trust the code, then check ADRs in `docs/decisions/` for the rationale of deliberate deviations.