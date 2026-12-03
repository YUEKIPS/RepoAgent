"""Lightweight JSON-completion LLM abstraction for MemP build/adjust/judge."""

from copy import deepcopy
from typing import Protocol

from repoagent.models.base import ModelServiceError


class MemoryLLM(Protocol):
    model_id: str

    def complete_json(
        self, system: str, user: str, *, max_tokens: int | None = None
    ) -> dict: ...


class AdapterMemoryLLM:
    """Wrap ChatCompletionsAdapter (or ModelSession) for MemP JSON calls."""

    def __init__(self, adapter):
        target = getattr(adapter, "adapter", adapter)
        if not hasattr(target, "complete_json"):
            raise ValueError("memory_llm_requires_complete_json")
        self._adapter = target
        self.model_id = getattr(target, "model_id", "unknown")

    def complete_json(
        self, system: str, user: str, *, max_tokens: int | None = None
    ) -> dict:
        return self._adapter.complete_json(system, user, max_tokens=max_tokens)


class ScriptedMemoryLLM:
    """Deterministic scripted JSON responses for offline tests."""

    def __init__(
        self,
        responses: list[dict | Exception],
        *,
        model_id: str = "scripted-memory-llm-v1",
    ):
        self.model_id = model_id
        self.responses = deepcopy(responses)
        self.calls: list[dict] = []

    def complete_json(
        self, system: str, user: str, *, max_tokens: int | None = None
    ) -> dict:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        if not self.responses:
            raise ModelServiceError("Memory LLM script exhausted")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if not isinstance(item, dict):
            raise ModelServiceError(code="invalid_model_response")
        return item
