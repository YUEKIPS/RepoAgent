"""本地SDK传输辅助；只注入MockTransport，绝不访问真实服务。"""

import inspect
import json
import tempfile
from pathlib import Path
from uuid import uuid4

import httpx2
from openai import AsyncOpenAI

from repoagent.execution.model_session import ModelSession
from repoagent.execution.usage_store import UsageStore
from repoagent.models.chat_completions import ChatCompletionsAdapter
from repoagent.models.config import ModelConfig
from repoagent.tools.protocol import ARGUMENTS


def model_config(**changes):
    config = ModelConfig.load(
        Path(__file__).resolve().parents[2] / "config/deepseek-model.example.json"
    )
    return ModelConfig.model_validate(config.model_dump() | changes)


def response(content=None, *, calls=None, finish="stop", usage=True):
    """构造SDK兼容响应JSON；可指定内容、工具和用量，只作为本地传输夹具。"""
    if isinstance(content, str):
        try:
            obj = json.loads(content)
        except ValueError:
            pass
        else:
            if isinstance(obj, dict) and obj.get("kind") in {"plan", "answer"} and set(obj) == {"kind", obj["kind"]}:
                obj = obj[obj["kind"]]
            if isinstance(obj, dict) and "answer_status" in obj:
                for citation in obj.get("citations", []):
                    for key in ("repo_id", "source_kind", "snapshot_id", "source_version_id", "commit", "path"):
                        citation.pop(key, None)
            content = json.dumps(obj)
    if calls:
        for item in calls:
            try:
                params = json.loads(item["function"]["arguments"])
            except (ValueError, KeyError, TypeError):
                continue
            argument_type = ARGUMENTS.get(item.get("function", {}).get("name"))
            if isinstance(params, dict) and argument_type and "repo_id" in argument_type.model_fields:
                params.setdefault("repo_id", "fixture")
                item["function"]["arguments"] = json.dumps(params)
    value = {
        "id": "completion-test",
        "object": "chat.completion",
        "created": 0,
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": calls,
                    "reasoning_content": "private-reasoning-never-log",
                },
            }
        ],
    }
    if usage:
        value["usage"] = {
            "prompt_tokens": 123,
            "completion_tokens": 25,
            "total_tokens": 148,
            "prompt_cache_hit_tokens": 100,
            "prompt_cache_miss_tokens": 23,
        }
    return httpx2.Response(200, json=value, headers={"x-request-id": "request-test"})


def model_with(handler, **kwargs):
    """创建并返回注入httpx2.MockTransport的DeepSeek适配器。

    handler生成本地HTTP响应；kwargs可覆盖配置，不访问远程服务。
    附独立非金额记录并保留临时目录引用，验证真实SDK格式及用量接入。
    """
    config = kwargs.pop("config", model_config())
    native_first = kwargs.pop("native_first", False)
    content_review = kwargs.pop("content_review", False)
    if "request_timeout" in kwargs:
        config = config.model_copy(
            update={"request_timeout_seconds": kwargs.pop("request_timeout")}
        )
    if kwargs:
        unknown = set(kwargs) - {"budget", "usage_store"}
        if unknown:
            raise ValueError("Unknown test options")
    shared = kwargs.pop("usage_store", kwargs.pop("budget", None))
    shared_suffix = str(uuid4()) if shared is not None else ""
    directory = tempfile.TemporaryDirectory(prefix="repoagent-usage-test-")
    budget = shared or UsageStore(Path(directory.name) / "usage.sqlite3")
    count = 0

    async def transport(request):
        """包装本地handler，兼容同步/异步响应并生成可区分的服务身份，避免误触物理请求去重。"""
        nonlocal count
        count += 1
        result = handler(request)
        if inspect.isawaitable(result):
            result = await result
        if result.status_code == 200 and (count > 1 or shared_suffix):
            body = result.json()
            body["id"] += f"-{count}-{shared_suffix}"
            return httpx2.Response(
                200,
                json=body,
                headers={"x-request-id": f"request-test-{count}-{shared_suffix}"},
            )
        return result

    def factory(timeout):
        """按timeout创建使用MockTransport的SDK客户端，隔离环境代理及真实网络。"""
        return AsyncOpenAI(
            api_key="unit-test-not-a-real-key",
            base_url=config.base_url,
            max_retries=0,
            timeout=timeout,
            http_client=httpx2.AsyncClient(
                transport=httpx2.MockTransport(transport), trust_env=False, verify=False
            ),
        )

    model = ModelSession(
        ChatCompletionsAdapter(
            config, api_key="unit-test-not-a-real-key", client_factory=factory,
            native_first=native_first, content_review=content_review,
        ),
        budget,
    )
    model._test_directory = directory
    return model
