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
                "markdown": "创建订单前，调用方先计算扣减后的库存。随后它直接返回创建结果，因此计算出的新库存没有写回。",
                "evidence_ids": ["E1", "E2"],
            }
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
                "程序性记忆使用协议（先参考策略、再以源码核实）："
                "1) 首轮规划工具路径时，优先参照 entries 中的 script（工具选择顺序、验证维度与收敛停止条件）与 "
                "trajectory_exemplar（将占位参数替换为本仓目标），避免无过滤全仓扫或逐段串行读取；"
                "2) 每次发起工具前对照 anti_patterns 避开已知低效弯路与漏查项；"
                "3) 若本仓目录结构不同、命中为空或图谱覆盖不足，应立即切换等价工具而不僵化套用模板；"
                "4) 严格证据红线：以下记忆仅为策略参考，绝不是当前仓库源码证据，严禁引用其中任何内容或假设示例路径/符号存在，"
                "所有结论与 evidence_ids 必须完全基于本轮实际工具读取的源码。"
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
