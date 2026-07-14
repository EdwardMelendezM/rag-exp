"""Streamlit app para revisión ciega por psicología.

Uso:
    streamlit run evaluation/blind_review_app/app.py

Flujo:
1. Carga results/*.json.
2. Para cada sesión muestra transcript + output anonimizado (label A/B/C/D).
3. El evaluador puntúa 5 criterios Likert.
4. Las respuestas se guardan en evaluation/blind_review_app/responses.csv.
5. El mapping real↔A/B/C/D está en _mapping_<seed>.json (NO visible al evaluador).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from evaluation.blind_review_app.randomization import BlindRandomizer

APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR.parent.parent / "results"
RESPONSES_CSV = APP_DIR / "responses.csv"
MAPPING_PATH = APP_DIR / "_mapping_default.json"
RUBRIC_PATH = APP_DIR / "rubric.yaml"


@st.cache_data
def load_rubric() -> list[dict]:
    with RUBRIC_PATH.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data["criteria"]


@st.cache_data
def load_results(results_dir_str: str) -> list[dict]:
    """Carga todos los archivos de resultados y los aplana en una lista de items."""
    results_dir = Path(results_dir_str)
    items: list[dict] = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name in {"manifest.json"}:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, list):
            continue
        for r in data:
            items.append(
                {
                    "source_file": path.name,
                    "arch": path.stem.split("_fold")[0],
                    "session_id": r.get("participant_id"),
                    "transcript_T": r.get("transcript_T", ""),
                    "variant": r.get("variant", ""),
                    "prediction": r,
                }
            )
    return items


def main() -> None:
    st.title("Revisión ciega — rag-exp")
    st.caption(
        "Anónimo para el evaluador. El mapping real↔label vive en un archivo "
        "separado al que esta app NO accede en la UI."
    )

    seed = st.sidebar.number_input("Seed de randomización", value=42, step=1)
    mapping_path = APP_DIR / f"_mapping_{seed}.json"
    if mapping_path.exists():
        randomizer = BlindRandomizer.load(mapping_path)
        st.sidebar.success(f"Mapping cargado de {mapping_path.name}")
    else:
        randomizer = BlindRandomizer(seed=int(seed))
        st.sidebar.info("Mapping nuevo — se creará al exportar.")

    items = load_results(str(RESULTS_DIR))
    if not items:
        st.error(f"No se encontraron resultados en {RESULTS_DIR}")
        return

    if "idx" not in st.session_state:
        st.session_state.idx = 0

    item = items[st.session_state.idx % len(items)]
    label = randomizer.assign(arch=item["arch"], session_id=item["session_id"])
    st.progress((st.session_state.idx + 1) / len(items))
    st.subheader(f"Sesión {st.session_state.idx + 1}/{len(items)} — Arquitectura: {label}")

    with st.expander("Transcript", expanded=True):
        st.text(item["transcript_T"] or "(no transcript_T)")

    pred = item["prediction"]
    st.markdown(f"**Predicción:** `{pred.get('phq8_binary_pred')}`")
    st.markdown(f"**Racional:** {pred.get('rationale', '')}")
    if pred.get("evidence_quotes"):
        st.markdown("**Citas:**")
        for q in pred["evidence_quotes"]:
            st.markdown(f"- _{q}_")
    if pred.get("criteria_cited"):
        st.markdown("**Criterios citados:** " + ", ".join(pred["criteria_cited"]))

    st.markdown("---")
    st.markdown("### Rúbrica")
    scores: dict[str, int] = {}
    for crit in load_rubric():
        scores[crit["id"]] = st.slider(
            crit["label"],
            min_value=1,
            max_value=5,
            value=3,
            key=f"score_{item['session_id']}_{crit['id']}",
        )

    cols = st.columns(3)
    if cols[0].button("← Anterior"):
        st.session_state.idx = max(0, st.session_state.idx - 1)
        st.rerun()
    if cols[2].button("Siguiente →"):
        _save_response(item, label, scores)
        st.session_state.idx += 1
        st.rerun()
    if cols[1].button("Guardar mapping"):
        randomizer.save(mapping_path)
        st.success(f"Mapping guardado en {mapping_path.name}")


def _save_response(item: dict, label: str, scores: dict[str, int]) -> None:
    """Append la respuesta del evaluador a responses.csv."""
    row = {
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "session_id": item["session_id"],
        "label": label,
        "arch_blinded": label,  # el archivo de mapping tiene el real
        **{f"score_{k}": v for k, v in scores.items()},
    }
    df = pd.DataFrame([row])
    if RESPONSES_CSV.exists():
        df.to_csv(RESPONSES_CSV, mode="a", header=False, index=False)
    else:
        df.to_csv(RESPONSES_CSV, mode="w", header=True, index=False)


if __name__ == "__main__":
    main()
