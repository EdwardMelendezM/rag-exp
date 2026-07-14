# ADR 0002: Self-RAG se implementa como aproximación prompt-based, no como reentrenamiento de reflection tokens

## Contexto

El plan original (sección 5.2) proponía implementar Self-RAG "partiendo de la implementación de referencia de Asai et al.". Self-RAG (Asai et al., 2023) introduce **reflection tokens** (`[Retrieve]`, `[IsREL]`, `[IsSUP]`, `[IsUSE]`) que se entrenan dentro del modelo mediante una loss específica que combina generación de tokens estándar con predicción de estos tokens especiales.

Para reproducir fielmente Self-RAG necesitaríamos:
1. Fine-tuning del modelo base con la loss multi-task de Self-RAG.
2. Acceso a los datos de entrenamiento pre-procesados.
3. Capacidad de cómputo para el fine-tune (multi-GPU).
4. Modificar la arquitectura del modelo para emitir los reflection tokens.

Esto está fuera del alcance de una tesis de máster con timeline ajustado.

## Decisión

Implementamos Self-RAG como **aproximación prompt-based**: en vez de reflection tokens entrenados, usamos prompts separados que elicitan el mismo comportamiento (`yes/no`, `relevant/irrelevant`, JSON de crítica). El nombre refleja esto: **`SelfRagInspiredDetector`**, no `SelfRagDetector`.

El docstring del módulo declara explícitamente esta limitación para preservar honestidad académica.

## Consecuencias

**Positivas:**
- Reproducible sin acceso a GPU de entrenamiento.
- Mismas primitivas (retrieve / critique) que Self-RAG, comparabilidad conceptual preservada.
- La variable aislada en la comparación es "self-reflection" (sí/no, retrieve/critique), no "modelo con reflection tokens" — lo cual está bien documentado.

**Negativas:**
- Los reflection tokens de Self-RAG están acoplados al modelo durante el entrenamiento. Una implementación prompt-based nunca será bit-equivalente.
- El comportamiento es aproximado; el modelo puede no calibrar tan fino como un Self-RAG nativo.

**Mitigación:**
- El ADR queda registrado en `docs/decisions/0002-...md`.
- El nombre de la clase (`SelfRagInspiredDetector`) lo deja claro en el código.
- El docstring del módulo explica la limitación.
- Las tablas comparativas de la tesis deben mencionar explícitamente que Self-RAG es prompt-based en esta implementación.

## Estado

Aceptado — implementado en `src/architectures/self_rag_inspired.py`.