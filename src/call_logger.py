"""CallLogger: registra cada llamada al LLM en JSONL append-only.

Cada línea contiene timestamp, modelo, hashes de prompt/respuesta, tokens
estimados, latencia, éxito/error. Diseñado para auditoría posterior y
para alimentar el cálculo de costes.

Uso:
    logger = CallLogger(Path("results/raw/llm_calls.jsonl"))
    logger.log(model="claude-sonnet-4-6", prompt="...", response="...",
               latency_ms=1234, input_tokens=80, output_tokens=40, success=True)
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class CallRecord:
    """Un registro inmutable de una llamada al LLM."""

    ts: str
    model: str
    prompt_hash: str
    prompt_chars: int
    response_hash: str
    response_chars: int
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    success: bool
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def hash_text(text: str) -> str:
    """SHA256 hex corto (16 chars) — suficiente para auditoría."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class CallLogger:
    """Append-only JSONL logger para llamadas LLM."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        *,
        model: str,
        prompt: str,
        response: str,
        latency_ms: int,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        success: bool = True,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CallRecord:
        """Registra una llamada. Devuelve el CallRecord persistido."""
        record = CallRecord(
            ts=datetime.now(tz=timezone.utc).isoformat(),
            model=model,
            prompt_hash=hash_text(prompt),
            prompt_chars=len(prompt),
            response_hash=hash_text(response),
            response_chars=len(response),
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            success=success,
            error=error,
            metadata=metadata or {},
        )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        return record

    def read_all(self) -> list[CallRecord]:
        """Lee todos los registros (útil para tests y análisis)."""
        if not self.path.exists():
            return []
        records: list[CallRecord] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            records.append(CallRecord(**json.loads(line)))
        return records


def time_call() -> tuple[float, Callable[[], int]]:
    """Context manager-friendly helper. Returns (start_time, stop_fn).
    stop_fn() -> elapsed_ms.
    """
    start = time.perf_counter()

    def stop() -> int:
        return int((time.perf_counter() - start) * 1000)

    return start, stop
