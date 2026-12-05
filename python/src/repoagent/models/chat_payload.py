"""Render the model-visible Chat Completions payload for graph_v3 without transport effects."""

import json

from repoagent.execution.contracts import (
    ModelRequest,
    ParagraphAnswer,
)
from repoagent.models.base import ModelServiceError
from repoagent.models.config import ModelConfig
from repoagent.models.response_json import encode_json as encode
from repoagent.tools.search import source_lines


def compact_schema(value):
    """递归压缩schema展示元信息，返回新结构。

    去掉schema节点的title，但properties/$defs中的键名是业务字段名，不能误删名为title的字段。
    """
    if isinstance(value, dict):
        return {
            key: {name: compact_schema(child) for name, child in item.items()}
            if key in ("properties", "$defs")
            else compact_schema(item)
            for key, item in value.items()
            if key != "title"
        }
    if isinstance(value, list):
        return [compact_schema(item) for item in value]
    return value


def build_payload(
    request: ModelRequest,
    config: ModelConfig,
    max_tokens: int | None,
    *,
    native_thinking="default",
    continuation=(),
    static_schema=False,
) -> dict:
    if request.available_tools and config.output.tools != "native":
        raise ModelServiceError(code="unsupported_model_capability")
    model_id = config.model
    schema = ParagraphAnswer.model_json_schema()
    example = {
        "answer_status": "answered",
        "paragraphs": [
            {
                "paragraph_id": "P1",
                "markdown": "`create_order()` (`orders/service.py:42`) computes decremented stock in memory and returns an `OrderDraft` without persisting inventory.",
                "evidence_ids": ["E1"],
            },
            {
                "paragraph_id": "P2",
                "markdown": "## Execution Flow\n\n- `orders/service.py:44`: returns `OrderDraft(remaining=item.stock - qty)` (`persist=False` by default).\n- `orders/inventory.py:18`: `commit_stock()` handles persistence separately.",
                "evidence_ids": ["E1", "E2"],
            },
        ],
        "limitations": [],
    }
    definitions = schema.pop("$defs", {})
    if definitions:
        schema["$defs"] = definitions
    system = (
        request.instruction
        + "\nReturn native tool calls if permitted or this JSON object: "
        + encode(compact_schema(schema))
        + "\nJSON example: "
        + encode(example)
    )
    content = {
        "query": request.query.model_dump(exclude={"policy"}),
        "evidence": [
            {
                **item.model_dump(),
                "text": "".join(
                    f"{item.start_line + index}: {line}"
                    for index, line in enumerate(source_lines(item.text))
                ),
            }
            for item in request.evidence
        ],
        "omitted_observations": request.omitted_observations,
        "remaining_model_requests_including_this": request.remaining_model_requests,
        "remaining_tool_calls": request.remaining_tool_calls,
        "retrieval_stop_reason": request.retrieval_stop_reason,
        "source_restrictions": request.source_restrictions,
        "citation_policy": {
            "allowed_source_evidence_ids": [
                item.evidence_id for item in request.evidence
            ],
            "tool_operation_ids_citable": False,
        },
    }
    if request.observation_notes:
        content["previous_failure_summary"] = request.observation_notes
    if request.repair_feedback:
        content["citation_repair"] = request.repair_feedback
    if request.session_messages:
        content["prior_session_messages_as_data"] = request.session_messages
    if request.procedural_memory:
        content["procedural_memory_guidance_not_source_evidence"] = {
            "usage_note": (
                "Procedural memory hints (supplementary checklist only—NEVER source evidence): "
                "1) Use scripts and trajectory_exemplar as optional workflow reminders (verification checks, static graph hops, scoped searches, batched reads); "
                "NEVER let them suppress explore_behavior on open/unknown-entry questions or trigger premature stopping before all core definitions, branches, and callers are verified in source; "
                "2) Check anti_patterns to avoid known detours or missed branches; "
                "3) If the current repo layout differs or a probe misses, pivot immediately to equivalent tools; "
                "4) Strict evidence boundary: never cite these entries or assume placeholder paths/symbols exist—all conclusions and evidence_ids must come solely from source snippets read in this turn."
            ),
            "entries": request.procedural_memory,
        }
    model_observations = [
        o for o in request.observations if not (o.call.call_id or "").startswith("initial-")
    ]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": encode(content)},
    ]
    if continuation:
        from repoagent.models.cache_context import native_messages

        messages += native_messages(continuation, model_observations, allow_unexecuted=True)
    else:
        for observation in model_observations:
            call = observation.call
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call.call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": encode(call.arguments),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.call_id,
                    "content": encode(
                        observation.outcome.model_dump(exclude_none=True)
                    ),
                }
            )
    payload = {
        "model": model_id,
        "messages": messages,
        "stream": request.stream,
        "temperature": int(config.generation.temperature)
        if config.generation.temperature.is_integer()
        else config.generation.temperature,
        "response_format": {"type": "json_object"},
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    extra = json.loads(json.dumps(config.generation.extra_body))
    extra.update(config.capabilities.thinking_body(native_thinking))
    if extra:
        payload["extra_body"] = extra
    if request.stage == "act" and request.available_tools:
        payload["tools"] = [
            {"type": "function", "function": compact_schema(tool)}
            for tool in request.available_tools
        ]
        payload["tool_choice"] = "auto"
    return payload
