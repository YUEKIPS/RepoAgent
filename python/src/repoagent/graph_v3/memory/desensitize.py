"""Desensitization, repo-key normalization, and heuristic factor extraction."""

import re
from pathlib import Path
from urllib.parse import urlsplit

from repoagent.graph_v3.index import terms

from .models import EntryScope, MemoryEntry, TaskType, TrajectoryStep, TurnTrajectory

SHA64_RE = re.compile(r"\b[a-f0-9]{64}\b")
EVIDENCE_ID_RE = re.compile(r"\bE[1-9][0-9]*\b")
LINE_RANGE_RE = re.compile(
    r"(?:#L\d+(?:-L\d+)?|:\d+(?:[-–]\d+)?|第\s*\d+(?:\s*[-–~到至]\s*\d+)?\s*行)"
)
FILE_PATH_RE = re.compile(
    r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z][A-Za-z0-9_]{0,9}"
    r"|\b[A-Za-z0-9_-]+\.(?:py|pyi|ts|tsx|js|jsx|mjs|cjs|java|go|rs|cs|cpp|cc|c|h|hpp|php|sql|ya?ml|json|toml|sh|ps1)\b"
)
QUOTED_LITERAL_RE = re.compile(r'["\'`][^"\'`]{2,80}["\'`]')
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{1,40}|[\u4e00-\u9fff]{2,8}")
IDENT_ONLY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{2,64}$")
CAMEL_IDENT_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")
LONG_SNAKE_RE = re.compile(r"(?<![<A-Za-z0-9_])[a-z][a-z0-9]*(?:_[a-z0-9]+){2,}(?![>A-Za-z0-9_])")

PRESERVED_TECHNICAL_TOKENS = {
    # RepoAgent tools & schema/protocol fields
    "list_files", "find_text", "find_definitions", "query_relations", "read_lines",
    "explore_behavior", "symbol_id", "symbol_ids", "target_id", "max_depth",
    "start_line", "end_line", "next_cursor", "evidence_ids", "host_control",
    "insufficient_evidence", "anti_patterns", "trajectory_exemplar", "key_facts",
    "args_template", "procedural_memory", "tool_calls", "max_tool_calls",
    "include_package_data", "install_requires", "extras_require", "setup_requires",
    "python_requires", "package_data", "entry_points", "test_suite",
    # Placeholders & generic task/programming terms
    "source_file", "module_dir", "target_symbol", "target_method", "target_class",
    "flag_param", "config_key", "domain_keyword", "literal_or_error_text",
    "user_question", "path_pattern", "target_line", "target_symbol_id",
    "repo_root", "module_file", "line_range", "evidence_id",
    "cross_layer", "entry_point", "call_chain", "read_only",
    # Common Python dunders / stdlib / HTTP terms
    "__init__", "__enter__", "__exit__", "__wrapped__", "__version__", "__call__",
    "__getattr__", "__setattr__", "__delattr__", "__all__", "__name__", "__main__",
    "__aenter__", "__aexit__", "__iter__", "__next__", "__len__", "__getitem__",
    "functools", "inspect", "asyncio", "typing", "urllib", "http", "https",
    "pyproject", "setuptools", "pytest", "mypy",
}

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "what", "where", "when",
    "why", "how", "does", "did", "do", "is", "are", "was", "were", "be", "been",
    "being", "has", "have", "had", "can", "will", "would", "could", "should",
    "may", "might", "must", "not", "into", "about", "there", "here", "which",
    "who", "whom", "whose", "their", "them", "they", "these", "those", "its",
    "it", "in", "on", "at", "to", "of", "or", "by", "as", "if", "an", "no", "so",
    "than", "then", "such", "some", "any", "all", "more", "most", "other", "only",
    "also", "between", "through", "during", "before", "after", "under", "over",
    "using", "used", "use", "make", "get", "set", "way", "case", "instead",
    "rather", "just", "even", "still", "actually", "specifically", "behavior",
    "question", "repository", "codebase", "project", "source",
    "代码", "仓库", "实现", "请问", "一下", "什么", "哪里", "如何", "怎么", "是否", "这个", "那个",
}

GENERIC_REPO_TOKENS = {
    "github.com", "gitlab.com", "bitbucket.org", "unknown", "local", "repo",
    "src", "code", "app", "lib", "org", "com", "net", "io", "py", "js", "ts", "go",
}

TASK_PATTERNS: list[tuple[TaskType, tuple[str, ...]]] = [
    (
        "unanswerable",
        ("是否存在", "有没有实现", "是否支持", "does it support", "is there any", "not implemented"),
    ),
    (
        "cross_layer",
        ("前端", "后端", "一致", "字段", "跨模块", "跨层", "frontend", "backend", "contract", "mismatch"),
    ),
    (
        "exception",
        ("异常", "错误", "失败", "报错", "超时", "降级", "兜底", "捕获", "回滚", "校验失败",
         "error", "exception", "fail", "timeout", "fallback", "catch", "raise", "throw", "invalid"),
    ),
    (
        "flow",
        ("流程", "链路", "调用", "流转", "经过", "触发", "执行顺序", "生命周期", "如何工作", "为什么",
         "flow", "pipeline", "trace", "lifecycle", "call chain", "propagate", "how does", "why"),
    ),
    (
        "location",
        ("哪里", "在哪", "定义", "位于", "位置", "入口", "文件", "配置在哪",
         "where", "defined", "definition", "located", "find", "entry point"),
    ),
]

TASK_FACT_LABELS: dict[TaskType, str] = {
    "location": "locate symbol definition and source position",
    "flow": "trace cross-function call flow and state transitions",
    "exception": "verify exception handling error paths and edge cases",
    "cross_layer": "verify cross-layer or cross-module contract consistency",
    "unanswerable": "confirm missing implementation and document evidence gaps",
    "general": "read-only repository investigation and evidence verification",
}


def normalize_repo_key(repository: str) -> str:
    raw = (repository or "").strip()
    if not raw:
        return "unknown"
    parsed = urlsplit(raw)
    if parsed.scheme in {"http", "https", "ssh", "git"} and parsed.netloc:
        path = parsed.path.rstrip("/").removesuffix(".git").lstrip("/")
        return f"{parsed.netloc.lower()}/{path.lower()}"
    try:
        resolved = Path(raw).resolve()
        return resolved.name.lower() or raw.lower()
    except OSError:
        return raw.replace("\\", "/").rstrip("/").split("/")[-1].lower()


ENVELOPE_LINE_RE = re.compile(
    r"^(?:Repository:|Fixed commit:|Analyze only the supplied fixed source tree\.)\s*.*$",
    re.IGNORECASE,
)


def strip_prompt_envelope(question: str) -> str:
    """Remove benchmark wrapper headers so factor extraction focuses on the real question."""
    kept = [
        line
        for line in (question or "").splitlines()
        if not ENVELOPE_LINE_RE.match(line.strip())
    ]
    cleaned = "\n".join(kept).strip()
    return cleaned or (question or "").strip()


def infer_task_type(question: str) -> TaskType:
    lowered = strip_prompt_envelope(question).lower()
    for task_type, cues in TASK_PATTERNS:
        if any(cue in lowered for cue in cues):
            return task_type
    return "general"


def repo_name_tokens(repo_key: str | None) -> set[str]:
    """Extract distinctive org/repo tokens from a normalized repo_key for global stripping."""
    if not repo_key:
        return set()
    cleaned = repo_key.strip().lower().replace("\\", "/")
    parts = [part for part in cleaned.split("/") if part]
    tokens: set[str] = set()
    for part in parts:
        if "." in part or part in GENERIC_REPO_TOKENS:
            continue
        if len(part) >= 3:
            tokens.add(part)
        for sub in re.split(r"[-_]+", part):
            if len(sub) >= 3 and sub not in GENERIC_REPO_TOKENS and sub not in STOP_WORDS:
                tokens.add(sub)
    return tokens


def extract_heuristic_factors(
    question: str,
    task_type: TaskType | None = None,
    *,
    limit: int = 6,
    exclude_repo_key: str | None = None,
) -> list[str]:
    core = strip_prompt_envelope(question)
    resolved = task_type or infer_task_type(core)
    excluded = repo_name_tokens(exclude_repo_key)
    factors: list[str] = [TASK_FACT_LABELS[resolved]]
    seen = {factors[0].lower()}
    for token in WORD_RE.findall(core):
        cleaned = token.strip("._-")
        low = cleaned.lower()
        if len(cleaned) < 2 or low in STOP_WORDS or low in excluded or low in seen:
            continue
        seen.add(low)
        factors.append(cleaned)
        if len(factors) >= limit:
            break
    if len(factors) < 3:
        for extra in terms(core):
            low = extra.lower()
            if len(extra) >= 2 and low not in STOP_WORDS and low not in excluded and low not in seen:
                seen.add(low)
                factors.append(extra)
                if len(factors) >= limit:
                    break
    return factors[:limit]


def top_directory(path: str) -> str:
    cleaned = (path or "").replace("\\", "/").strip("/")
    if not cleaned:
        return "<repo_root>"
    parts = [part for part in cleaned.split("/") if part]
    if len(parts) == 1:
        return "<source_file>"
    return f"{parts[0]}/<module_file>"


def extract_trajectory_identifiers(trajectory: TurnTrajectory) -> set[str]:
    """Extract repo-specific symbol/method/flag names observed in a trajectory for global scrubbing."""
    found: set[str] = set()

    def consider(raw: str) -> None:
        token = (raw or "").strip()
        if not token or len(token) < 4:
            return
        low = token.lower()
        if low in PRESERVED_TECHNICAL_TOKENS or low in STOP_WORDS or low in GENERIC_REPO_TOKENS:
            return
        if token.startswith("__") and token.endswith("__"):
            return
        if IDENT_ONLY_RE.fullmatch(token):
            # Keep single-word lowercase English words out; target snake_case or CamelCase symbols.
            if "_" in token or any(ch.isupper() for ch in token[1:]) or (
                token[0].isupper() and any(ch.islower() for ch in token[1:]) and len(token) >= 6
            ):
                found.add(token)

    for step in trajectory.steps:
        args = step.arguments or {}
        if step.name == "find_definitions" and isinstance(args.get("name"), str):
            for part in re.split(r"[.\s]+", args["name"]):
                consider(part)
        elif step.name == "find_text" and isinstance(args.get("text"), str):
            text = args["text"].strip()
            if IDENT_ONLY_RE.fullmatch(text):
                consider(text)
    for match in CAMEL_IDENT_RE.findall(strip_prompt_envelope(trajectory.question)):
        consider(match)
    for match in LONG_SNAKE_RE.findall(strip_prompt_envelope(trajectory.question)):
        consider(match)
    return found


def desensitize_text(
    text: str,
    *,
    scope: EntryScope,
    repo_tokens: set[str] | None = None,
    extra_identifiers: set[str] | None = None,
) -> str:
    result = SHA64_RE.sub("<symbol_id>", text or "")
    result = EVIDENCE_ID_RE.sub("<evidence_id>", result)
    result = LINE_RANGE_RE.sub("<line_range>", result)
    if scope == "global":
        result = FILE_PATH_RE.sub("<source_file>", result)
        for token in sorted(repo_tokens or (), key=len, reverse=True):
            pattern = re.compile(rf"(?<![<A-Za-z0-9_]){re.escape(token)}(?![>A-Za-z0-9_])", re.IGNORECASE)
            result = pattern.sub("<repo>", result)
        for ident in sorted(extra_identifiers or (), key=len, reverse=True):
            if ident.lower() in PRESERVED_TECHNICAL_TOKENS:
                continue
            flags = 0 if any(ch.isupper() for ch in ident) else re.IGNORECASE
            pattern = re.compile(rf"(?<![<A-Za-z0-9_]){re.escape(ident)}(?![>A-Za-z0-9_])", flags)
            result = pattern.sub("<target_symbol>", result)

        def _scrub_long_snake(match: re.Match[str]) -> str:
            token = match.group(0)
            if token.lower() in PRESERVED_TECHNICAL_TOKENS:
                return token
            return "<target_symbol>"

        result = LONG_SNAKE_RE.sub(_scrub_long_snake, result)
    return " ".join(result.split())


def normalize_repo_path(path: str) -> str:
    """Keep a clean relative repo path for repo-scoped memories without line anchors or traversal."""
    cleaned = (path or "").replace("\\", "/").strip().lstrip("/")
    cleaned = LINE_RANGE_RE.sub("", cleaned).strip()
    if not cleaned or ".." in cleaned.split("/"):
        return "<source_file>"
    return cleaned[:160]


def desensitize_arguments(
    tool_name: str, arguments: dict, *, scope: EntryScope
) -> dict:
    args = dict(arguments or {})
    if tool_name == "list_files":
        out = {}
        if args.get("path"):
            out["path"] = "<module_dir>" if scope == "global" else normalize_repo_path(str(args["path"]))
        if args.get("pattern"):
            out["pattern"] = "<path_pattern>" if scope == "global" else str(args["pattern"])
        if args.get("language"):
            out["language"] = str(args["language"])
        if "depth" in args:
            out["depth"] = args["depth"]
        return out

    if tool_name == "find_text":
        out = {
            "text": "<literal_or_error_text>"
            if scope == "global"
            else desensitize_text(str(args.get("text", "")), scope="repo")[:48] or "<literal_text>"
        }
        if args.get("path"):
            out["path"] = "<module_dir>" if scope == "global" else normalize_repo_path(str(args["path"]))
        if args.get("language"):
            out["language"] = str(args["language"])
        return out

    if tool_name == "find_definitions":
        out = {}
        if args.get("name"):
            out["name"] = (
                "<target_symbol>"
                if scope == "global"
                else desensitize_text(str(args["name"]), scope="repo")[:64] or "<repo_symbol>"
            )
        if args.get("path"):
            out["path"] = "<source_file>" if scope == "global" else normalize_repo_path(str(args["path"]))
        if args.get("line") is not None:
            out["line"] = "<target_line>"
        return out

    if tool_name == "query_relations":
        out = {"symbol_id": "<symbol_id>"}
        if args.get("target_id"):
            out["target_id"] = "<target_symbol_id>"
        if args.get("direction"):
            out["direction"] = args["direction"]
        if args.get("kinds"):
            out["kinds"] = list(args["kinds"])
        if args.get("max_depth") is not None:
            out["max_depth"] = args["max_depth"]
        return out

    if tool_name == "read_lines":
        ranges = args.get("ranges") or []
        templated = []
        for item in ranges[:3]:
            if not isinstance(item, dict):
                continue
            path_val = str(item.get("path", ""))
            templated.append(
                {
                    "path": "<source_file>" if scope == "global" else normalize_repo_path(path_val),
                    "start_line": "<start_line>",
                    "end_line": "<end_line>",
                }
            )
        return {"ranges": templated or [{"path": "<source_file>", "start_line": "<start_line>", "end_line": "<end_line>"}]}

    if tool_name == "explore_behavior":
        out = {"question": "<user_question>"}
        if args.get("keywords"):
            out["keywords"] = (
                ["<domain_keyword>"]
                if scope == "global"
                else [desensitize_text(str(k), scope="repo")[:32] for k in args["keywords"][:3]]
            )
        if args.get("symbol_ids"):
            out["symbol_ids"] = ["<symbol_id>"]
        if args.get("path"):
            out["path"] = "<module_dir>" if scope == "global" else normalize_repo_path(str(args["path"]))
        return out

    cleaned = {}
    for key, value in args.items():
        if isinstance(value, str):
            cleaned[key] = desensitize_text(value, scope=scope)
        elif isinstance(value, list):
            cleaned[key] = [
                desensitize_text(item, scope=scope) if isinstance(item, str) else item
                for item in value[:4]
            ]
        else:
            cleaned[key] = value
    return cleaned


def desensitize_entry(
    entry: MemoryEntry,
    *,
    source_repo_key: str | None = None,
    extra_identifiers: set[str] | None = None,
) -> MemoryEntry:
    scope = entry.scope
    tokens = (
        repo_name_tokens(source_repo_key or entry.repo_key)
        if scope == "global"
        else set()
    )
    idents = set(extra_identifiers or ()) if scope == "global" else set()
    title = desensitize_text(entry.title, scope=scope, repo_tokens=tokens, extra_identifiers=idents)
    if scope == "global":
        title = QUOTED_LITERAL_RE.sub("<literal>", title)
    key_facts = []
    seen_facts = set()
    for fact in entry.key_facts:
        if scope == "global" and fact.strip().lower() in tokens:
            continue
        cleaned = desensitize_text(fact, scope=scope, repo_tokens=tokens, extra_identifiers=idents)
        if cleaned and cleaned not in {"<repo>", "<target_symbol>"} and cleaned.lower() not in seen_facts:
            seen_facts.add(cleaned.lower())
            key_facts.append(cleaned)
    script = [
        desensitize_text(step, scope=scope, repo_tokens=tokens, extra_identifiers=idents)
        for step in entry.script
        if step and step.strip()
    ]
    exemplar = [
        TrajectoryStep(
            step=idx,
            tool=step.tool,
            args_template=desensitize_arguments(step.tool, step.args_template, scope=scope),
            goal=desensitize_text(step.goal, scope=scope, repo_tokens=tokens, extra_identifiers=idents),
        )
        for idx, step in enumerate(entry.trajectory_exemplar, start=1)
    ]
    anti_patterns = []
    seen_anti = set()
    for item in entry.anti_patterns:
        cleaned = desensitize_text(item, scope=scope, repo_tokens=tokens, extra_identifiers=idents)
        if cleaned and cleaned.lower() not in seen_anti:
            seen_anti.add(cleaned.lower())
            anti_patterns.append(cleaned)
    return entry.model_copy(
        update={
            "repo_key": None if scope == "global" else entry.repo_key,
            "title": title or TASK_FACT_LABELS[entry.task_type],
            "key_facts": key_facts or [TASK_FACT_LABELS[entry.task_type]],
            "script": script,
            "trajectory_exemplar": exemplar,
            "anti_patterns": anti_patterns,
        }
    )


def has_repo_specific_structure(trajectory: TurnTrajectory) -> bool:
    """Detect whether a trajectory navigates concrete repo files or module directories."""
    paths: set[str] = set()
    module_dirs: set[str] = set()

    def _record(raw_path: str) -> None:
        cleaned = (raw_path or "").replace("\\", "/").strip("/")
        if not cleaned:
            return
        parts = [p for p in cleaned.split("/") if p]
        if not parts:
            return
        paths.add(cleaned)
        if "." in parts[-1]:
            if len(parts) > 1:
                module_dirs.add("/".join(parts[:-1]))
        else:
            module_dirs.add("/".join(parts))

    for step in trajectory.steps:
        if not step.ok:
            continue
        args = step.arguments or {}
        if args.get("path"):
            _record(str(args["path"]))
        for item in args.get("ranges") or []:
            if isinstance(item, dict) and item.get("path"):
                _record(str(item["path"]))
        for out_path in step.output_paths or []:
            _record(str(out_path))
    for snippet in trajectory.cited_snippets:
        if isinstance(snippet, dict) and snippet.get("path"):
            _record(str(snippet["path"]))
    return bool(module_dirs) or len(paths) >= 1


def format_tool_trace(
    trajectory: TurnTrajectory,
    *,
    max_steps: int = 30,
    head: int = 10,
    tail: int = 20,
    include_evidence_ids: bool = False,
) -> list[dict]:
    """Render a compact, path-free diagnostic tool trace preserving full or head+tail steps."""
    steps = trajectory.steps or []
    cited_ids = set(trajectory.cited_evidence_ids or ())

    def _summarize(step_no: int, step) -> dict:
        args = step.arguments or {}
        item: dict = {
            "step": step_no,
            "tool": step.name,
            "ok": step.ok,
        }
        if step.error_code:
            item["error"] = step.error_code
        if step.hit_count is not None:
            item["hit_count"] = step.hit_count
        if step.name in {"find_text", "list_files", "explore_behavior"}:
            item["scoped"] = bool(args.get("path") or args.get("language"))
        elif step.name == "read_lines":
            item["ranges"] = len(args.get("ranges") or [])
        if step.evidence_ids:
            item["cited"] = bool(set(step.evidence_ids) & cited_ids)
            if include_evidence_ids:
                item["evidence_ids"] = list(step.evidence_ids)
        if step.truncated:
            item["truncated"] = True
        return item

    total = len(steps)
    if total <= max_steps or head + tail >= total:
        return [_summarize(idx, step) for idx, step in enumerate(steps, start=1)]

    omitted = total - head - tail
    rendered = [_summarize(idx, step) for idx, step in enumerate(steps[:head], start=1)]
    rendered.append({"omitted_steps": omitted})
    tail_start = total - tail + 1
    rendered.extend(
        _summarize(idx, step)
        for idx, step in enumerate(steps[-tail:], start=tail_start)
    )
    return rendered
