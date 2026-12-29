"""The only module that calls a paid API. A failed call never becomes a made-up answer."""

from __future__ import annotations

import os
import time
from typing import Any

from pydantic import BaseModel

from rag_evals.config import settings
from rag_evals.generation.models import Model, required_env_var


class InvalidResponse(ValueError):
    """The answer was refused, cut off or empty, or it does not match the schema."""


class LLM:
    """One model, a limit on the number of calls, and a log of them in ``calls``.

    Mode ``live`` calls the API, ``auto`` does so if the key is set. Mode ``mock``, the
    default, raises an error on every call, so that no test or notebook can cost money.
    """

    def __init__(self, model: Model | str | None = None, *, mode: str | None = None) -> None:
        self.model = str(model or settings.rag_evals_default_model)
        env = required_env_var(self.model)
        self.mode = "mock" if self.model == "mock" else mode or settings.rag_evals_backend
        if self.mode not in {"auto", "live", "mock"}:
            raise ValueError(f"Unknown backend: {self.mode}")
        if self.mode == "auto":
            self.mode = "live" if env and os.getenv(env) else "mock"
        if self.mode == "live" and env and not os.getenv(env):
            raise RuntimeError(f"{env} is not set. {self.model} needs it: put it in .env.")
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """One request. ``max_tokens`` includes the reasoning tokens."""
        cap = settings.llm_max_tokens if max_tokens is None else max_tokens
        if cap <= 0:
            raise ValueError("max_tokens must be positive")
        if self.mode == "mock":
            raise RuntimeError("Mock mode calls no model. Use --live or LLM(mode='live').")
        if len(self.calls) >= settings.llm_max_calls:
            raise RuntimeError("LLM call budget exhausted")
        request: dict[str, Any] = {
            "model": self.model.removeprefix("openai/"),
            "messages": messages,
            "max_completion_tokens": cap,
            "reasoning_effort": settings.reasoning_effort,
        }
        if response_format is not None:
            request["response_format"] = response_format
        event: dict[str, Any] = {
            "model": self.model,
            "status": "error",
            "prompt_tokens": None,
            "completion_tokens": None,
            "cost_usd": None,
        }
        self.calls.append(event)
        started = time.perf_counter()
        try:
            content = _send(request, event)
            event["status"] = "ok"
            return content
        finally:
            event["latency_ms"] = (time.perf_counter() - started) * 1000

    def ask(self, prompt: str, *, system: str | None = None, **kw: Any) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        return self.complete([*messages, {"role": "user", "content": prompt}], **kw)

    def structured[T: BaseModel](self, prompt: str, schema: type[T], *, system: str) -> T:
        """Ask for JSON in this schema, and check it again when it arrives."""
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        }
        raw = self.ask(prompt, system=system, response_format=response_format)
        try:
            return schema.model_validate_json(raw, strict=True)
        except ValueError as exc:
            if self.calls:
                self.calls[-1]["status"] = "invalid_schema"
            raise InvalidResponse(f"Invalid {schema.__name__} output") from exc


def _send(request: dict[str, Any], event: dict[str, Any]) -> str:
    """Send the request without retries and note the token counts in ``event``."""
    from openai import OpenAI

    with OpenAI(timeout=settings.llm_timeout, max_retries=0) as client:
        response = client.chat.completions.create(**request)
    event["resolved_model"] = response.model
    if response.usage:
        event["prompt_tokens"] = response.usage.prompt_tokens
        event["completion_tokens"] = response.usage.completion_tokens
    choice = response.choices[0]
    if choice.finish_reason != "stop" or getattr(choice.message, "refusal", None):
        raise InvalidResponse("Response refused or incomplete")
    content = choice.message.content
    if not content or not content.strip():
        raise InvalidResponse("Empty response")
    return str(content)
