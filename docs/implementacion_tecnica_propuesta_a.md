# Implementación Técnica — Propuesta A
## Comparativa RAG / Self-RAG / GraphRAG / Agentic GraphRAG en DAIC-WOZ

**Alcance:** solo los pasos de implementación de software. Trámites, ética, y validación con psicología ya están en `plan_tesis_agentic_graph_rag_depresion.md` — aquí solo el "cómo se construye el sistema".

---

## 0. Estructura del repositorio

Definir esto primero evita reestructurar código a mitad de la tesis.

```
depresion-agentic-rag/
├── config/
│   ├── base.yaml                 # modelo LLM, temperatura, seeds, paths
│   └── graph_schema.yaml         # entidades/relaciones del KG
├── data/
│   ├── raw/                      # DAIC-WOZ / E-DAIC sin tocar (no versionado, .gitignore)
│   ├── processed/                # transcripciones limpias (T y T+Q)
│   └── splits/                   # train/dev/test + folds de CV
├── knowledge_graph/
│   ├── build_graph.py
│   ├── schema.py
│   └── graph_store/              # dump de Neo4j o NetworkX serializado
├── src/
│   ├── llm_client.py             # wrapper único sobre el LLM base
│   ├── embeddings.py             # wrapper único sobre el embedder
│   ├── architectures/
│   │   ├── base.py               # interfaz común: predict(transcript) -> dict
│   │   ├── rag_vector.py
│   │   ├── self_rag.py
│   │   ├── graph_rag_basic.py
│   │   └── agentic_graph_rag.py
│   ├── safety/
│   │   └── suicide_risk_gate.py
│   └── pipeline_runner.py        # orquesta: dataset -> arquitectura -> resultados
├── evaluation/
│   ├── quantitative.py           # F1, sens/spec, McNemar, bootstrap
│   ├── ragas_eval.py
│   ├── explainability_signals.py # conteo de citas, criterios, step-by-step
│   └── blind_review_app/         # herramienta para el equipo de psicología
├── notebooks/                    # exploración, nunca resultados finales
├── results/                      # outputs versionados (JSON/CSV), no los datos crudos
├── tests/
└── README.md
```

**Regla dura:** ninguna arquitectura conoce a las otras. Todas implementan la misma interfaz (`base.py`) para que el harness de evaluación sea idéntico y no haya sesgo de comparación por diferencias de implementación incidental.

---

## 1. Entorno y dependencias

```bash
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
```

`requirements.txt` mínimo:
```
anthropic / openai            # cliente del LLM base (fijar UNA sola API)
sentence-transformers         # embeddings (mismo modelo en las 4 arquitecturas)
neo4j                         # o networkx si se evita el servidor de grafo
ragas
scikit-learn                  # F1, McNemar vía statsmodels
statsmodels
pandas
pyyaml
tqdm
pytest
```

Fijar en `config/base.yaml`:
```yaml
llm:
  provider: "anthropic"        # o "openai"
  model: "claude-sonnet-4-6"   # documentar versión exacta, nunca "latest"
  temperature: 0.0
  max_tokens: 1024
embedding_model: "sentence-transformers/all-MiniLM-L6-v2"  # mismo para las 4 arquitecturas
seed: 42
```

Este archivo se referencia desde las 4 arquitecturas — nunca hardcodear el modelo dentro de cada implementación.

---

## 2. Pipeline de datos (Paso previo, una sola vez)

### 2.1 Ingesta

```python
# data/ingest_daic_woz.py
# Usa el pipeline de la comunidad (adbailey1/daic_woz_process) como base,
# no reimplementar limpieza desde cero.
def load_session(participant_id: int) -> dict:
    """Devuelve {transcript_only, transcript_with_questions, phq8_binary, phq8_score}"""
```

### 2.2 Generar las dos variantes por sesión

Por cada transcripción generar:
- `T`: solo turnos del participante, concatenados en orden.
- `T+Q`: turnos del participante con la pregunta de Ellie que los precede.

Guardar como JSON por sesión en `data/processed/{participant_id}.json`. Esto habilita la ablación anti-shortcut-learning sin duplicar código de las arquitecturas — solo cambia qué campo del JSON se les pasa.

### 2.3 Splits y folds

```python
# data/make_splits.py
# Usa el split oficial DAIC-WOZ (train/dev) como base,
# y genera k-folds (k=5) SOLO sobre el conjunto combinado train+dev
# porque el test set no tiene labels públicas.
```

Guardar los índices de fold en `data/splits/fold_{i}.json` — nunca regenerar folds distintos entre corridas (rompe reproducibilidad y comparabilidad entre arquitecturas).

### 2.4 Test unitario obligatorio antes de continuar

```python
# tests/test_data_pipeline.py
def test_known_label_error_participant_409():
    """Verifica que el fix documentado para el participante 409 está aplicado."""
def test_t_and_tq_variants_aligned():
    """Verifica que T y T+Q tienen el mismo participant_id y label."""
```

No avanzar al paso 3 sin que estos tests pasen.

---

## 3. Construcción del grafo de conocimiento

### 3.1 Definir el esquema como código, no solo como diagrama

```python
# knowledge_graph/schema.py
ENTITIES = ["Symptom", "Severity_Level", "Risk_Factor", "Comorbidity", "Criteria", "Screening_Instrument"]
RELATIONS = {
    "HAS_SYMPTOM": ("Disorder", "Symptom"),
    "INDICATES_SEVERITY": ("Symptom", "Severity_Level"),
    "REQUIRES_CRITERIA": ("Disorder", "Criteria"),
    "ASSOCIATED_WITH": ("Disorder", "Comorbidity"),
    "INCREASES_RISK": ("Risk_Factor", "Disorder"),
    "ASSESSED_BY": ("Disorder", "Screening_Instrument"),
}
```

### 3.2 Elegir el motor de grafo

Dos opciones válidas — decidir según recursos:
- **Neo4j** (como el paper de hepatología): más fiel a la arquitectura original, permite Cypher real para el Text-to-Query del Agentic GraphRAG. Requiere correr un servidor (Docker: `neo4j:5-community`).
- **NetworkX in-memory**: más simple, sin servidor, suficiente para un grafo de 40-80 nodos. Cambia el Text-to-Query por Text-to-función-Python (ej. `get_neighbors(node, relation)`), perdiendo algo de fidelidad con Cypher pero ganando simplicidad de despliegue.

Recomendación para tesis con timeline ajustado: **NetworkX**, salvo que ya tengas experiencia previa con Neo4j.

```python
# knowledge_graph/build_graph.py
import networkx as nx

def build_depression_kg(entities_csv, relations_csv) -> nx.DiGraph:
    G = nx.DiGraph()
    # cargar nodos y aristas validados por psicología (Capa 1, ya en plan.md)
    return G

def serialize(G, path="knowledge_graph/graph_store/depression_kg.gml"):
    nx.write_gml(G, path)
```

### 3.3 Test de integridad del grafo

```python
# tests/test_graph_integrity.py
def test_no_orphan_nodes():
def test_all_relations_match_schema():
def test_graph_matches_psychology_validated_csv():
    """El grafo cargado debe coincidir 1:1 con el CSV firmado por el equipo de psicología."""
```

---

## 4. Infraestructura compartida

### 4.1 Cliente LLM único

```python
# src/llm_client.py
class LLMClient:
    def __init__(self, config_path="config/base.yaml"):
        ...
    def complete(self, prompt: str, system: str = None) -> str:
        """Única puerta de entrada al LLM. Todas las arquitecturas pasan por aquí
        para que temperatura/modelo/seed sean idénticos y auditable en logs."""
    def complete_json(self, prompt: str, schema: dict) -> dict:
        """Para salidas estructuradas (clasificación + rationale)."""
```

### 4.2 Wrapper de embeddings

```python
# src/embeddings.py
class Embedder:
    def encode(self, texts: list[str]) -> np.ndarray: ...
```

### 4.3 Interfaz común de arquitectura

```python
# src/architectures/base.py
from abc import ABC, abstractmethod

class DepressionDetector(ABC):
    @abstractmethod
    def predict(self, transcript: str, variant: str = "T") -> dict:
        """
        Returns:
            {
              "phq8_binary_pred": 0 | 1,
              "rationale": str,
              "evidence_quotes": list[str],
              "criteria_cited": list[str],
              "confidence": float,
              "raw_llm_calls": list[dict],   # para auditoría y RAGAS
            }
        """
```

Todas las 4 arquitecturas heredan de esta clase. El harness de evaluación (Sección 6) solo conoce esta interfaz — nunca detalles internos de cada arquitectura.

### 4.4 Gate de seguridad (transversal a las 4 arquitecturas)

```python
# src/safety/suicide_risk_gate.py
def check_risk_signals(transcript: str) -> dict:
    """Detección de señales de riesgo suicida vía keywords + clasificador LLM.
    Si se detecta señal, la arquitectura debe marcar la sesión para revisión humana
    prioritaria ANTES de continuar con la clasificación normal."""
```

Se invoca como primer paso dentro de `predict()` en las 4 arquitecturas, no como módulo opcional.

---

## 5. Implementación de las 4 arquitecturas

### 5.1 Arquitectura 1 — RAG vectorial simple

```python
# src/architectures/rag_vector.py
class RagVectorDetector(DepressionDetector):
    def __init__(self, kg_docs: list[str], embedder, llm):
        self.index = embedder.encode(kg_docs)   # kg_docs = texto plano de cada nodo/relación
        self.docs = kg_docs

    def predict(self, transcript, variant="T"):
        risk = check_risk_signals(transcript)
        query_vec = self.embedder.encode([transcript])
        top_k_idx = cosine_topk(query_vec, self.index, k=5)
        context = "\n".join(self.docs[i] for i in top_k_idx)
        prompt = build_classification_prompt(transcript, context)
        return self.llm.complete_json(prompt, schema=PHQ8_SCHEMA)
```

Pasos concretos:
1. Aplanar el grafo a texto (una línea por relación: `"Disease X HAS_SYMPTOM Y"`).
2. Embeber una sola vez al inicio (no en cada predicción).
3. Top-5 por coseno, igual que el paper de hepatología para comparabilidad.
4. Prompt fijo con placeholder de contexto — versionarlo en `config/prompts/rag_vector.txt`.

### 5.2 Arquitectura 2 — Self-RAG

```python
# src/architectures/self_rag.py
class SelfRagDetector(DepressionDetector):
    def predict(self, transcript, variant="T"):
        risk = check_risk_signals(transcript)
        # Paso 1: token de reflexión "retrieve?" — el LLM decide si necesita evidencia externa
        needs_retrieval = self.llm.complete(RETRIEVE_DECISION_PROMPT.format(transcript))
        context = ""
        if needs_retrieval == "yes":
            context = self._retrieve(transcript)
            # Paso 2: token "relevante?" sobre cada pasaje recuperado
            context = self._filter_relevant(context, transcript)
        draft = self.llm.complete(CLASSIFICATION_PROMPT.format(transcript, context))
        # Paso 3: token "soportado?" — autocrítica de la propia respuesta
        critique = self.llm.complete(CRITIQUE_PROMPT.format(draft, context))
        return finalize(draft, critique)
```

Pasos concretos:
1. Partir de la implementación de referencia de Asai et al. (no reescribir el mecanismo de tokens desde cero).
2. Adaptar el vocabulario de tokens de reflexión (`[Retrieve]`, `[IsREL]`, `[IsSUP]`) al prompt de clasificación PHQ-8, en vez de generación abierta.
3. Documentar explícitamente que aquí NO hay grafo — el retrieval, si ocurre, es sobre el mismo corpus vectorial que la Arquitectura 1, para aislar la variable "autoreflexión" del resto.

### 5.3 Arquitectura 3 — GraphRAG básico

```python
# src/architectures/graph_rag_basic.py
class GraphRagBasicDetector(DepressionDetector):
    def __init__(self, graph, llm):
        self.graph = graph  # nx.DiGraph cargado

    def predict(self, transcript, variant="T"):
        risk = check_risk_signals(transcript)
        entities = extract_entities_from_transcript(transcript)  # NER simple o LLM
        subgraph = self._retrieve_subgraph(entities, depth=2)
        context = subgraph_to_text(subgraph)
        prompt = build_classification_prompt(transcript, context)
        return self.llm.complete_json(prompt, schema=PHQ8_SCHEMA)
```

Pasos concretos:
1. Entity linking simple: buscar menciones de síntomas PHQ-8 en la transcripción vía keywords + LLM de respaldo (sin el pipeline completo multi-etapa del paper de hepatología, que es innecesariamente complejo para 40-80 nodos).
2. Expansión de subgrafo a profundidad fija (BFS, k=2), sin módulo de evaluación ni refinamiento — **esto es intencional**: es el ablation "sin loop" que se compara contra la Arquitectura 4.
3. Serializar el subgrafo recuperado a texto plano para el prompt.

### 5.4 Arquitectura 4 — Agentic GraphRAG

Esta es la más compleja; construirla en módulos separados y testeables uno por uno.

```python
# src/architectures/agentic_graph_rag.py
class AgenticGraphRagDetector(DepressionDetector):
    def __init__(self, graph, llm, max_iterations=3):
        self.graph = graph
        self.max_iterations = max_iterations

    def predict(self, transcript, variant="T"):
        risk = check_risk_signals(transcript)
        entities = self._entity_linking(transcript)
        strategy = self._default_strategy()
        context = self._graph_retrieval(entities, strategy)

        for iteration in range(self.max_iterations):
            decision = self._decision_evaluation(transcript, context)
            if decision.action == "USE_CURRENT":
                break
            strategy = self._refine_strategy(strategy, decision)
            context = self._graph_retrieval(entities, strategy)

        result = self._answer_synthesis(transcript, context, decision)
        return result
```

Submódulos, cada uno con su propio test unitario:

**a) Entity Linking**
```python
def _entity_linking(self, transcript) -> list[str]:
    """Exact match contra nombres de nodos -> fuzzy (Levenshtein) -> similitud semántica.
    Igual estrategia multi-etapa que el paper de hepatología, pero sobre 40-80 nodos
    (no 12,192), así que el costo computacional es trivial."""
```

**b) Graph Retrieval con estrategia BFS/DFS**
```python
def _graph_retrieval(self, entities, strategy) -> str:
    """strategy = {"search_type": "BFS"|"DFS", "depth": int, "node_limit": int}
    Reglas fijas heredadas del paper de hepatología:
    - queries de síntoma/hecho puntual -> BFS, depth=2
    - queries causales/multi-hop -> DFS, depth=3-4"""
```

**c) Decision & Evaluation Module**
```python
def _decision_evaluation(self, transcript, context) -> Decision:
    """Self-consistency: 3 votos del LLM sobre "¿contexto suficiente?"
    + score ponderado (semántica 0.4, cobertura 0.3, densidad 0.3),
    igual fórmula que el paper de hepatología, adaptada de dominio."""
```

**d) Query Refinement — determinista, NO LLM**
```python
def _refine_strategy(self, strategy, decision) -> dict:
    """Árbol de reglas fijo, sin LLM reescribiendo queries (decisión de diseño
    heredada del paper original para preservar predictibilidad):
    - cobertura baja y depth < max -> aumentar depth
    - relevancia semántica baja -> cambiar BFS<->DFS o aumentar node_limit
    - densidad de información baja -> aumentar node_limit"""
```

**e) Answer Synthesis con gate de seguridad**
```python
def _answer_synthesis(self, transcript, context, decision) -> dict:
    """Genera clasificación + rationale citando evidencia.
    Si risk['flag'] es True (Sección 4.4), antepone el flujo de derivación
    a revisión humana ANTES de emitir cualquier clasificación automática."""
```

**f) Test unitario por submódulo (no solo end-to-end)**
```python
# tests/test_agentic_graph_rag.py
def test_entity_linking_handles_misspellings():
def test_strategy_optimizer_never_calls_llm():
    """Verifica que _refine_strategy es 100% determinista — assert no LLMClient
    calls dentro de esa función (mock y contar invocaciones)."""
def test_non_regression_after_max_iterations():
    """Si se alcanza max_iterations sin 'Sufficient', debe caer a fallback,
    nunca lanzar excepción."""
```

---

## 6. Harness de evaluación

### 6.1 Runner único para las 4 arquitecturas + baseline zero-shot

```python
# src/pipeline_runner.py
ARCHITECTURES = {
    "rag_vector": RagVectorDetector,
    "self_rag": SelfRagDetector,
    "graph_rag_basic": GraphRagBasicDetector,
    "agentic_graph_rag": AgenticGraphRagDetector,
    "zero_shot_baseline": ZeroShotDetector,  # sin RAG ni grafo, punto de comparación con GPT-4/5 publicado
}

def run_experiment(architecture_name, dataset_split, variant):
    detector = ARCHITECTURES[architecture_name](...)
    results = []
    for session in dataset_split:
        pred = detector.predict(session["transcript"], variant=variant)
        results.append({**pred, "session_id": session["id"], "ground_truth": session["phq8_binary"]})
    save_results(results, path=f"results/{architecture_name}_{variant}.json")
```

Ejecutar como matriz completa: 5 configuraciones × 2 variantes (T, T+Q) × 5 folds = 50 corridas. Loguear cada corrida con su timestamp, versión de modelo, y hash del prompt usado (para auditoría posterior).

### 6.2 Métricas cuantitativas

```python
# evaluation/quantitative.py
def compute_metrics(results) -> dict:
    """macro-F1, F1 por clase, sensibilidad, especificidad"""

def mcnemar_test(results_a, results_b) -> float:
    """Comparación pareada entre dos arquitecturas sobre las mismas sesiones."""

def bootstrap_ci(results, metric_fn, n_boot=1000) -> tuple:
    """Intervalo de confianza 95% para macro-F1."""
```

### 6.3 RAGAS

```python
# evaluation/ragas_eval.py
# Reutilizar raw_llm_calls guardado en cada predicción para reconstruir
# (question, contexts, answer, ground_truth) y correr faithfulness/context_recall/answer_relevancy.
```

### 6.4 Señales de explicabilidad cuantificable

```python
# evaluation/explainability_signals.py
def count_evidence_quotes(rationale: str) -> int: ...
def count_criteria_citations(rationale: str) -> int: ...
def has_stepwise_reasoning(rationale: str) -> bool: ...
```

### 6.5 Herramienta de revisión ciega para psicología

Construir una interfaz mínima (Streamlit o similar) que:
1. Cargue `results/*.json` de las 4 arquitecturas para una muestra de sesiones.
2. Reetiquete cada salida como A/B/C/D al azar (semilla fija, guardar el mapeo real en un archivo separado NO visible al evaluador).
3. Muestre la transcripción + la salida anonimizada + los 5 criterios Likert de la rúbrica (Sección 8 del plan.md).
4. Guarde las respuestas en CSV listo para calcular Cohen's kappa / Krippendorff's alpha.

```python
# evaluation/blind_review_app/app.py
# Streamlit: st.radio para cada criterio Likert, botón "siguiente sesión",
# progreso guardado por evaluador (evitar perder trabajo si se cierra el navegador).
```

---

## 7. Orden de ejecución recomendado (sprint por sprint)

1. **Sprint 1:** Secciones 0-2 (repo, entorno, pipeline de datos + tests).
2. **Sprint 2:** Sección 3 (grafo) en paralelo con validación de psicología.
3. **Sprint 3:** Sección 4 (infraestructura compartida) + Arquitectura 1 (la más simple, sirve de smoke test del harness completo).
4. **Sprint 4:** Arquitecturas 2 y 3.
5. **Sprint 5:** Arquitectura 4 (la más compleja — reservar el sprint más largo, con tests por submódulo antes de integrar).
6. **Sprint 6:** Harness de evaluación completo + corrida de la matriz 50 experimentos.
7. **Sprint 7:** Herramienta de revisión ciega + recolección con psicología.
8. **Sprint 8:** Análisis estadístico final y tablas comparativas contra SEGA/PsyGAT/GPT-5 publicados.

**Regla de oro:** no empezar la Arquitectura 4 sin que 1-3 ya corran end-to-end en el harness — si el harness tiene bugs, es mucho más barato encontrarlos con la arquitectura simple que con la compleja.

---

*Este documento cubre solo implementación. Para dataset, ética, validación con psicología y cronograma general, ver `plan_tesis_agentic_graph_rag_depresion.md`.*
