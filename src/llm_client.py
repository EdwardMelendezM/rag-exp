"""LLMClient: única puerta de entrada al modelo de lenguaje.

Responsabilidades:
- Wrap del SDK de Anthropic (no filtramos detalles a las arquitecturas)
- Retry con backoff exponencial y jitter (tenacity)
- Timeout por llamada
- Logging JSONL de cada llamada (CallLogger)
- Tracking de coste (CostTracker) — se inyecta para poderlo compartir
- Salida estructurada vía tool_use (más fiable que pedir JSON en el prompt)
- FakeLLMClient para tests sin red

Las arquitecturas SOLO ven este cliente — no importan `anthropic` directamente.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.call_logger import CallLogger, time_call
from src.cost_tracker import CostTracker
from src.utils.config import load_config

if TYPE_CHECKING:
    from anthropic.types import Message as AnthropicMessage

# Imports de runtime — el SDK de Anthropic es dependencia declarada en pyproject.
from anthropic import (
    Anthropic,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

# --- Errores reintentables ----------------------------------------------


class TransientLLMError(Exception):
    """Error transitorio (rate limit, timeout, 5xx) — reintentable."""


class PermanentLLMError(Exception):
    """Error permanente (input inválido, 4xx no-retriable) — no reintentar."""


# --- Tipos de retorno ----------------------------------------------------


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float
    model: str
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClientLike(Protocol):
    """Contrato mínimo que las arquitecturas consumen."""

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse: ...
    def complete_json(
        self, prompt: str, *, schema: dict[str, Any], system: str | None = None
    ) -> dict[str, Any]: ...
    @property
    def model(self) -> str: ...
    @property
    def cost_tracker(self) -> CostTracker: ...


# --- Cliente real --------------------------------------------------------


class LLMClient:
    """Cliente Anthropic con retry, logging y tracking de coste."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        logger: CallLogger | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self._cfg = load_config(config_path)
        self._model: str = self._cfg["llm"]["model"]
        self._temperature = float(self._cfg["llm"]["temperature"])
        self._max_tokens = int(self._cfg["llm"]["max_tokens"])
        self._top_k = int(self._cfg["llm"].get("top_k", 1))
        self._timeout_s = float(self._cfg["llm"]["timeout_s"])
        self._max_retries = int(self._cfg["llm"]["max_retries"])

        self._logger = logger or CallLogger(
            Path(self._cfg["paths"]["results_dir"]) / "raw" / "llm_calls.jsonl"
        )
        self._cost = cost_tracker or CostTracker()

        self._client = Anthropic(timeout=self._timeout_s)

    # --- API pública -----------------------------------------------------

    @property
    def model(self) -> str:
        return self._model

    @property
    def cost_tracker(self) -> CostTracker:
        return self._cost

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        """Una llamada de completion; texto libre."""
        return self._call_with_retry(
            messages=[{"role": "user", "content": prompt}],
            system=system,
            tools=None,
        )

    def complete_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> dict[str, Any]:
        """Salida estructurada vía tool_use. Devuelve el dict parseado.

        `schema` es un JSON Schema que se convierte en un tool Anthropic.
        El modelo DEBE invocarlo; extraemos su input.
        """
        tool = {
            "name": "structured_output",
            "description": "Return the result strictly following the JSON schema.",
            "input_schema": schema,
        }
        resp = self._call_with_retry(
            messages=[{"role": "user", "content": prompt}],
            system=system,
            tools=[tool],
            tool_choice={"type": "tool", "name": "structured_output"},
        )
        for block in resp.raw.get("content", []):
            if block.get("type") == "tool_use" and block.get("name") == "structured_output":
                result: dict[str, Any] = block.get("input", {})
                return result
        try:
            parsed: dict[str, Any] = json.loads(resp.text)
            return parsed
        except json.JSONDecodeError as exc:
            raise PermanentLLMError(
                f"Modelo no devolvió tool_use ni JSON parseable: {resp.text[:200]!r}"
            ) from exc

    # --- Internals -------------------------------------------------------

    def _call_with_retry(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: dict[str, Any] | None = None,
    ) -> LLMResponse:
        retry_decorator = retry(
            reraise=True,
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential_jitter(initial=1, max=10),
            retry=retry_if_exception_type(TransientLLMError),
        )
        return retry_decorator(self._do_call)(
            messages=messages,
            system=system,
            tools=tools,
            tool_choice=tool_choice,
        )

    def _do_call(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: dict[str, Any] | None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "top_k": self._top_k,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice

        _, stop = time_call()
        try:
            response = self._client.messages.create(**kwargs)
        except (APIConnectionError, APITimeoutError, RateLimitError) as exc:
            latency = stop()
            self._logger.log(
                model=self._model,
                prompt=str(messages),
                response="",
                latency_ms=latency,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                success=False,
                error=f"transient: {exc!r}",
            )
            raise TransientLLMError(str(exc)) from exc
        except APIStatusError as exc:
            latency = stop()
            status = getattr(exc, "status_code", None)
            retriable = status == 429 or (status is not None and 500 <= status < 600)
            self._logger.log(
                model=self._model,
                prompt=str(messages),
                response="",
                latency_ms=latency,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                success=False,
                error=f"status={status}: {exc!r}",
            )
            if retriable:
                raise TransientLLMError(str(exc)) from exc
            raise PermanentLLMError(str(exc)) from exc

        latency = stop()
        text = self._extract_text(response)
        in_tok = getattr(response.usage, "input_tokens", 0)
        out_tok = getattr(response.usage, "output_tokens", 0)
        cost = self._cost.add(model=self._model, input_tokens=in_tok, output_tokens=out_tok)

        self._logger.log(
            model=self._model,
            prompt=str(messages),
            response=text,
            latency_ms=latency,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            success=True,
        )

        raw = {
            "content": [{"type": "text", "text": text}],
            "model": response.model,
        }
        return LLMResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency,
            cost_usd=cost,
            model=response.model,
            raw=raw,
        )

    @staticmethod
    def _extract_text(response: AnthropicMessage) -> str:
        parts: list[str] = []
        for block in getattr(response, "content", []) or []:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "\n".join(parts)


# --- Fake client para tests ---------------------------------------------


class FakeLLMClient:
    """Cliente LLM determinista para tests.

    Devuelve respuestas configuradas o genera respuestas válidas para
    prompts JSON conocidos (classify, risk_gate) según el contenido del
    prompt. NO hace red ni gasta dinero.
    """

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responses = responses or {}
        self._cost = CostTracker()

    def complete(self, prompt: str, *, system: str | None = None) -> LLMResponse:
        self.calls.append({"prompt": prompt, "system": system, "method": "complete"})
        text = self._resolve(prompt)
        return LLMResponse(
            text=text,
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(text) // 4),
            latency_ms=1,
            cost_usd=0.0,
            model="fake-llm",
            raw={"content": [{"type": "text", "text": text}]},
        )

    def complete_json(
        self,
        prompt: str,
        *,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "system": system, "method": "complete_json"})
        text = self._resolve(prompt)
        try:
            parsed: dict[str, Any] = json.loads(text)
            return parsed
        except json.JSONDecodeError:
            return _default_for_schema(schema)

    def _resolve(self, prompt: str) -> str:
        for marker, resp in self._responses.items():
            if marker in prompt:
                return resp
        return ""

    @property
    def model(self) -> str:
        return "fake-llm"

    @property
    def cost_tracker(self) -> CostTracker:
        return self._cost

    def seed(self, responses: dict[str, str]) -> FakeLLMClient:
        self._responses.update(responses)
        return self


def _default_for_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Genera un valor JSON que cumple el schema, para tests."""
    if schema.get("type") != "object":
        return {}
    out: dict[str, Any] = {}
    for name, prop in schema.get("properties", {}).items():
        t = prop.get("type")
        if t == "string":
            if "enum" in prop:
                out[name] = prop["enum"][0]
            else:
                out[name] = "stub"
        elif t == "number":
            out[name] = 0.5
        elif t == "integer":
            out[name] = 0
        elif t == "boolean":
            out[name] = False
        elif t == "array":
            out[name] = []
        elif t == "object":
            out[name] = _default_for_schema(prop)
        else:
            out[name] = None
    return out
