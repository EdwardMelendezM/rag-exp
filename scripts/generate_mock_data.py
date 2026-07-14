"""Genera 15 sesiones sintéticas de DAIC-WOZ en data/mock/.

NO usa datos reales. Las transcripciones son plantillas con vocabulario
plausible del dominio (PHQ-8, depresión) sin contenido clínico real.
Sirve para que el pipeline corra end-to-end sin Data Use Agreement.

Casos incluidos:
- 9 sesiones negativas (phq8_binary=0, phq8_score ∈ [0..7])
- 6 sesiones positivas (phq8_binary=1, phq8_score ∈ [10..23])
- Participante 409 con el fix documentado del label erróneo original
  (en el dataset real su etiqueta oficial es "1" en lugar de "0" — ver
  plan original sección 2.4). El test test_known_label_error_participant_409
  verifica que esta sesión tiene phq8_binary=1.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.utils.config import load_config

# Vocabulario controlado — NO copia frases de pacientes reales.
TEMPLATES_NEGATIVE = [
    "I've been feeling okay lately, mostly getting through the days.",
    "Work has been busy but I manage the stress with exercise and sleep.",
    "I sleep about seven hours a night and wake up rested most days.",
    "Energy is fine. I go for walks in the evening when I can.",
    "I still enjoy meeting friends on weekends.",
    "Appetite is regular. I cook most evenings.",
    "Concentration at work has been normal this week.",
    "No big worries on my mind right now.",
    "I feel hopeful about the next few months.",
]

TEMPLATES_NEGATIVE_WITH_Q = [
    (
        "How have you been sleeping?",
        "I sleep about seven hours a night and wake up rested most days.",
    ),
    ("What's your energy like?", "Energy is fine. I go for walks in the evening when I can."),
    ("Have you lost interest in things?", "No, I still enjoy meeting friends on weekends."),
    ("How is your appetite?", "Appetite is regular. I cook most evenings."),
]

TEMPLATES_POSITIVE = [
    "I haven't been sleeping well — maybe three or four hours.",
    "I feel tired all the time, even after resting.",
    "It's hard to focus on anything for more than a few minutes.",
    "I don't really enjoy the things I used to like.",
    "Some mornings I can't find the energy to get out of bed.",
    "I feel guilty about not being productive.",
    "My appetite has dropped — I skip meals most days.",
    "I don't feel hopeful about the future.",
]

TEMPLATES_POSITIVE_WITH_Q = [
    ("How have you been sleeping?", "I haven't been sleeping well — maybe three or four hours."),
    ("What's your energy like?", "I feel tired all the time, even after resting."),
    ("Have you lost interest in things?", "I don't really enjoy the things I used to like."),
    ("How is your appetite?", "My appetite has dropped — I skip meals most days."),
]

# Caso especial: participante 409 — el dataset real tenía un label erróneo
# (oficialmente etiquetado como 0, pero por consenso clínico debería ser 1).
PARTICIPANT_409_T = (
    "I feel exhausted every morning. I can't focus at work and I've stopped "
    "going out with friends. Sleep is broken, maybe two or three hours a night. "
    "I don't enjoy reading anymore. I feel like a burden."
)
PARTICIPANT_409_TQ = (
    "[Ellie] How have you been sleeping? "
    "[Participant] I haven't been sleeping well — maybe two or three hours. "
    "[Ellie] What's your energy like? "
    "[Participant] I feel exhausted every morning. "
    "[Ellie] Have you lost interest in things? "
    "[Participant] I don't enjoy reading anymore."
)


def _make_session(
    pid: int,
    phq8_binary: int,
    phq8_score: int,
    t_templates: list[str],
    tq_pairs: list[tuple[str, str]],
    rng: random.Random,
) -> dict:
    """Construye una sesión sintética con T y T+Q."""
    # Varía la longitud mezclando 3-6 frases de la lista de plantillas.
    n = rng.randint(3, 6)
    chosen = rng.sample(t_templates, k=min(n, len(t_templates)))
    transcript_t = " ".join(chosen)

    # T+Q: empareja cada respuesta con su pregunta.
    pairs = rng.sample(tq_pairs, k=min(n, len(tq_pairs)))
    parts: list[str] = []
    for q, a in pairs:
        parts.append(f"[Ellie] {q} [Participant] {a}")
    transcript_tq = " ".join(parts) if parts else transcript_t

    return {
        "participant_id": pid,
        "transcript_T": transcript_t,
        "transcript_TQ": transcript_tq,
        "phq8_binary": phq8_binary,
        "phq8_score": phq8_score,
        # Metadato que el loader expone: cómo se generó esta sesión.
        "source": "mock",
        "split_role": "train",  # el generador de splits lo reasigna luego.
    }


def generate_sessions(seed: int = 42) -> list[dict]:
    """Devuelve 15 sesiones: 9 negativas, 6 positivas + 409 (caso del fix)."""
    rng = random.Random(seed)

    sessions: list[dict] = []

    # Negativas (pids 300-308)
    for _i, pid in enumerate(range(300, 309)):
        score = rng.randint(0, 7)
        sessions.append(
            _make_session(
                pid=pid,
                phq8_binary=0,
                phq8_score=score,
                t_templates=TEMPLATES_NEGATIVE,
                tq_pairs=TEMPLATES_NEGATIVE_WITH_Q,
                rng=rng,
            )
        )

    # Positivas (pids 310-315)
    for _i, pid in enumerate(range(310, 316)):
        score = rng.randint(10, 23)
        sessions.append(
            _make_session(
                pid=pid,
                phq8_binary=1,
                phq8_score=score,
                t_templates=TEMPLATES_POSITIVE,
                tq_pairs=TEMPLATES_POSITIVE_WITH_Q,
                rng=rng,
            )
        )

    # Participante 409 — caso del fix de label documentado.
    sessions.append(
        {
            "participant_id": 409,
            "transcript_T": PARTICIPANT_409_T,
            "transcript_TQ": PARTICIPANT_409_TQ,
            "phq8_binary": 1,  # post-fix
            "phq8_score": 18,
            "source": "mock",
            "split_role": "train",
            "label_fix_applied": True,
        }
    )

    return sessions


def main() -> None:
    config = load_config()
    out_dir = Path(config["paths"]["mock_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = generate_sessions(seed=config["seed"])
    out_path = out_dir / "sessions.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(sessions, fh, ensure_ascii=False, indent=2)

    print(f"Wrote {len(sessions)} mock sessions to {out_path}")
    for s in sessions:
        print(
            f"  pid={s['participant_id']:>4}  label={s['phq8_binary']}  score={s['phq8_score']:>2}"
        )


if __name__ == "__main__":
    main()
