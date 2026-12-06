"""Bind registered tools to the active source and classify dispatch outcomes."""

import sqlite3

from jsonschema import ValidationError as SchemaError
from pydantic import ValidationError

from repoagent.execution.contracts import ToolCall, ToolError, ToolOutcome
from repoagent.repositories.github import GitHubError
from repoagent.repositories.text import TEXT_ERRORS
from repoagent.repositories.tools import CursorStale
from repoagent.tools.store import (
    ToolParameterError,
    ToolUnreadablePathError,
)


class Dispatcher:
    """将已校验工具请求分发到固定注册表函数，不对模型输入使用任意属性访问。"""

    def __init__(self, tools, registry):
        if registry is None:
            raise ValueError("Dispatcher requires a sealed ToolRegistry")
        self.tools = tools
        self.registry = registry

    def execute(self, call: ToolCall) -> ToolOutcome:
        """执行call并返回带同一调用身份的ToolOutcome。

        未知工具/参数/不可读路径可反馈修正；完整性或存储故障不可恢复，不泄露原始错误。
        """

        def failed(code: str, recoverable: bool) -> ToolOutcome:
            return ToolOutcome(
                call_id=call.call_id or "missing",
                name=call.name,
                ok=False,
                error=ToolError(code=code, recoverable=recoverable),
            )

        try:
            params = self.registry.arguments(call)
        except KeyError:
            return failed("unknown_tool", True)
        except (ValueError, ValidationError, SchemaError):
            return failed("invalid_parameters", True)
        try:
            result = self.registry._execute_validated(call.name, params)
            return ToolOutcome(
                call_id=call.call_id or "missing",
                name=call.name,
                ok=True,
                result=result,
            )
        except CursorStale:
            return failed("cursor_stale", True)
        except GitHubError as error:
            recoverable = error.code in TEXT_ERRORS or error.code in {
                "rate_limited",
                "access_denied",
                "connection_or_tls_failed",
                "github_connect_timeout",
                "github_tls_timeout",
                "github_headers_timeout",
                "github_read_timeout",
                "github_connection_failed",
                "github_incomplete_response",
                "request_timeout",
                "network_time_limit",
                "network_byte_limit",
                "network_request_limit",
                "new_file_limit",
                "file_outside_readable_catalog",
                "cache_full_with_protected_content",
                "resource_not_visible",
                "credential_rejected",
                "cancelled",
                "repository_disk_limit",
                "source_retrieval_restricted",
                "unsupported_text_encoding",
            }
            return failed(error.code, recoverable)
        except ToolUnreadablePathError:
            return failed("unreadable_path", True)
        except ToolParameterError:
            return failed("invalid_parameters", True)
        except SchemaError:
            return failed("invalid_tool_output", True)
        except (OSError, ValueError, sqlite3.Error):
            return failed("tool_failure", False)
