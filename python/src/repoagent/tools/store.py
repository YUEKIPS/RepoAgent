"""Bounded text reading, pagination, and shared tool error helpers."""

import json

from repoagent.snapshots.repository import safe_relative
from repoagent.tools.search import source_lines

MAX_RESULT_BYTES = 32 * 1024


class ToolParameterError(ValueError):
    """调用方可在预算内修正的参数错误；区别于索引/快照系统故障。"""


class ToolUnreadablePathError(ValueError):
    """路径合法但不在快照可读覆盖内；反馈模型可改查候选，不掩盖完整性故障。"""


def integer(value: int, minimum: int, maximum: int) -> int:
    """检查value确为int且位于闭区间minimum～maximum；bool也拒绝，成功返回原值。"""
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Expected integer in [{minimum}, {maximum}]")
    return value


def json_size(value: dict) -> int:
    """返回value字典序列化后的UTF-8字节数，用于整个工具响应大小限制。"""
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def page_items(base: dict, rows: list, limit: int, cursor: int) -> dict:
    """按页数和32KiB响应上限截取rows，返回带next_cursor的分页结构。"""
    integer(limit, 1, 100)
    integer(cursor, 0, 2**31 - 1)
    result = base | {"items": [], "truncated": False, "next_cursor": None}
    for row in rows[cursor : cursor + limit]:
        result["items"].append(row)
        if json_size(result) + 512 > MAX_RESULT_BYTES:
            result["items"].pop()
            break
    end = cursor + len(result["items"])
    if end < len(rows):
        if end == cursor:
            raise ValueError("Result item exceeds tool limit")
        result["truncated"] = True
        result["next_cursor"] = end
    return result


def read_text_block(base, path, text, start_line=1, end_line=None, start_column=0):
    safe_relative(path)
    integer(start_line, 1, 2**31 - 1)
    integer(start_column, 0, 2**31 - 1)
    if end_line is not None:
        integer(end_line, start_line, 2**31 - 1)
    lines = source_lines(text)
    if not lines and start_line == 1 and start_column == 0:
        return base | {
            "path": path,
            "start_line": 1,
            "start_column": 0,
            "end_line": 0,
            "text": "",
            "file_empty": True,
            "file_total_lines": 0,
            "at_eof": True,
            "requested_range": {
                "start_line": start_line,
                "end_line": end_line,
                "start_column": start_column,
            },
            "returned_range": None,
            "range_complete": True,
            "truncated": False,
            "truncation_reason": None,
            "continuation": None,
            "next_file_range": None,
        }
    if not lines or start_line > len(lines):
        raise ToolParameterError("Start line outside file")
    if start_column >= len(lines[start_line - 1]) and start_column != 0:
        raise ToolParameterError("Start column outside line")
    requested_end = min(end_line if end_line is not None else len(lines), len(lines))
    last = min(requested_end, start_line + 199)
    result = base | {
        "path": path,
        "start_line": start_line,
        "start_column": start_column,
        "end_line": start_line,
        "text": "",
        "truncated": False,
        "continuation": None,
        "file_total_lines": len(lines),
        "file_empty": False,
        "at_eof": False,
        "requested_range": {
            "start_line": start_line,
            "end_line": end_line,
            "start_column": start_column,
        },
        "returned_range": None,
        "range_complete": False,
        "truncation_reason": None,
        "next_file_range": None,
    }
    remaining = min(16 * 1024, (MAX_RESULT_BYTES - json_size(result) - 512) // 2)
    for number in range(start_line, last + 1):
        column = start_column if number == start_line else 0
        line_text = lines[number - 1][column:]
        raw = line_text.encode("utf-8")
        piece = raw[:remaining].decode("utf-8", errors="ignore")
        if not piece:
            result["continuation"] = {"start_line": number, "start_column": column}
            result["truncation_reason"] = "byte_limit"
            break
        result["text"] += piece
        result["end_line"] = number
        remaining -= len(piece.encode("utf-8"))
        if len(piece) < len(line_text):
            result["continuation"] = {
                "start_line": number,
                "start_column": column + len(piece),
            }
            result["truncation_reason"] = "byte_limit"
            break
    else:
        if last < requested_end:
            result["continuation"] = {"start_line": last + 1, "start_column": 0}
            result["truncation_reason"] = "line_limit"
    result["truncated"] = result["continuation"] is not None
    result["range_complete"] = not result["truncated"]
    partial = result["continuation"] and result["continuation"]["start_column"] > 0
    result["at_eof"] = (
        result["end_line"] == len(lines) and not partial and not result["truncated"]
    )
    result["returned_range"] = {
        "start_line": start_line,
        "end_line": result["end_line"],
        "start_column": start_column,
    }
    if not result["at_eof"]:
        result["next_file_range"] = result["continuation"] or {
            "start_line": result["end_line"] + 1,
            "start_column": 0,
        }
    if json_size(result) > MAX_RESULT_BYTES:
        raise ValueError("Tool response limit exceeded")
    return result
