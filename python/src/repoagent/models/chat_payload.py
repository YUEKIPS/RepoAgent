"""Render the model-visible Chat Completions payload for graph_v3 without transport effects."""

import json

from repoagent.execution.contracts import ModelRequest
from repoagent.models.base import ModelServiceError
from repoagent.models.config import ModelConfig
from repoagent.models.response_json import encode_json as encode
from repoagent.tools.search import source_lines

MARKUP_FORMAT_SPEC = (
    "\nReturn native tool calls if permitted, or your final answer using ONLY `<section>` tags (plain Markdown inside; no JSON escaping):\n"
    '<section id="P1" evidence="E1">\n'
    "`create_order()` (`orders/service.py:42`) computes decremented stock in memory and returns an `OrderDraft` without persisting inventory.\n"
    "</section>\n\n"
    '<section id="P2" evidence="E1,E2">\n'
    "## Execution Flow\n\n"
    "```python\n"
    "draft = OrderDraft(remaining=item.stock - qty)  # persist=False by default\n"
    "```\n\n"
    "| Step | Symbol | Role |\n"
    "| --- | --- | --- |\n"
    "| 1 | `create_order` (`orders/service.py:44`) | Computes in-memory draft |\n"
    "| 2 | `commit_stock` (`orders/inventory.py:18`) | Persists inventory changes |\n"
    "</section>\n\n"
    '<section id="P3" evidence="E1,E2">\n'
    "## Summary\n\n"
    "Stock calculation stays in memory in `create_order()`; persistence is delegated to `commit_stock()`.\n"
    "</section>\n"
    "Optional only for blocking gaps: `<limitations>...</limitations>`. If unanswerable: `<insufficient_evidence>...</insufficient_evidence>`."
)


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
    system = request.instruction + MARKUP_FORMAT_SPEC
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
                "Procedural hints only (NEVER source evidence): "
                "1) Use script/trajectory_exemplar as optional workflow reminders without suppressing explore_behavior or stopping before core defs/branches/callers are verified; "
                "2) Check anti_patterns to avoid detours; "
                "3) Pivot immediately if repo layout differs or a probe misses; "
                "4) Never cite memory entries or assume placeholder names exist—cite only source read in this turn."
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
