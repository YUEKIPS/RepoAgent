"""Pydantic data models for graph_v3 procedural memory (MemP)."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MemoryMode = Literal["off", "script", "trajectory", "proceduralization"]
MemoryScope = Literal["layered", "global", "repo"]
EntryScope = Literal["global", "repo"]
UpdateMode = Literal["off", "stats", "validation", "adjustment"]
TaskType = Literal[
    "location", "flow", "exception", "cross_layer", "unanswerable", "general"
]
EntryStatus = Literal["active", "deprecated", "archived"]
QualityGrade = Literal["SKIP", "PASS_HIGH_QUALITY", "PASS_WITH_FRICTION", "FAIL"]


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class MemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: MemoryMode = "off"
    scope: MemoryScope = "layered"
    top_k: int = Field(default=3, ge=0, le=20)
    min_score: float = Field(default=0.18, ge=0.0, le=1.0)
    vector_min_score: float = Field(default=0.48, ge=0.0, le=1.0)
    second_entry_min_score: float = Field(default=0.58, ge=0.0, le=1.0)
    adjust_min_score: float = Field(default=0.56, ge=0.0, le=1.0)
    update: UpdateMode = "off"
    use_judge: bool = False
    use_llm_keywords: bool = False
    max_prompt_bytes: int = Field(default=4096, ge=256, le=32768)
    dedup_threshold: float = Field(default=0.74, ge=0.5, le=1.0)
    prune_min_hits: int = Field(default=5, ge=1)
    prune_max_fail_rate: float = Field(default=0.6, gt=0.0, le=1.0)
    max_anti_patterns: int = Field(default=3, ge=1, le=12)


class TrajectoryStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1)
    tool: str = Field(min_length=1)
    args_template: dict = Field(default_factory=dict)
    goal: str = ""


class MemoryStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hits: int = Field(default=0, ge=0)
    successes: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    repairs: int = Field(default=0, ge=0)
    avg_tool_calls: float = Field(default=0.0, ge=0.0)
    avg_total_tokens: float = Field(default=0.0, ge=0.0)
    last_used_at: str | None = None

    @property
    def success_rate(self) -> float:
        return self.successes / self.hits if self.hits else 0.0

    @property
    def effective_fail_rate(self) -> float:
        if not self.hits:
            return 0.0
        return (self.failures + 0.5 * self.repairs) / self.hits


class MemoryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_id: str = Field(min_length=1)
    scope: EntryScope = "global"
    repo_key: str | None = None
    task_type: TaskType = "general"
    title: str = Field(min_length=1)
    key_facts: list[str] = Field(default_factory=list)
    script: list[str] = Field(default_factory=list)
    trajectory_exemplar: list[TrajectoryStep] = Field(default_factory=list)
    anti_patterns: list[str] = Field(default_factory=list)
    source_model: str = "deterministic"
    status: EntryStatus = "active"
    version: int = Field(default=1, ge=1)
    stats: MemoryStats = Field(default_factory=MemoryStats)
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


class RecalledMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry: MemoryEntry
    score: float
    avefact_score: float | None = None
    bm25_score: float = 0.0
    rank: int = Field(ge=1)


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    completeness: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    efficiency: int = Field(ge=1, le=5)
    verdict: Literal["pass", "friction", "fail"]
    critique: str = ""
    confirmed_unanswerable: bool = False
    judge_model: str = ""

    @property
    def mean_score(self) -> float:
        return round((self.completeness + self.groundedness + self.efficiency) / 3.0, 3)


class ToolStepSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    name: str
    arguments: dict = Field(default_factory=dict)
    ok: bool = True
    error_code: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    output_paths: list[str] = Field(default_factory=list)
    output_symbol_ids: list[str] = Field(default_factory=list)
    read_spans: list[dict] = Field(default_factory=list)
    hit_count: int | None = None
    truncated: bool = False


class TurnTrajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    turn_id: str
    repo_key: str
    snapshot_id: str
    commit: str
    question: str
    model_id: str
    memory_mode: MemoryMode = "off"
    memory_scope: MemoryScope = "layered"
    memory_top_k: int = 0
    recalled_memories: list[dict] = Field(default_factory=list)
    memory_prompt_bytes: int = 0
    steps: list[ToolStepSummary] = Field(default_factory=list)
    execution_status: str
    error: str | None = None
    answer_status: str | None = None
    citation_validation: str = "none"
    answer_text: str = ""
    cited_evidence_ids: list[str] = Field(default_factory=list)
    cited_snippets: list[dict] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    repair_rounds: int = 0
    format_retries: int = 0
    initial_issues: dict[str, str] = Field(default_factory=dict)
    tool_calls: int = 0
    model_requests: int = 0
    max_tool_calls: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hit_input_tokens: int = 0
    elapsed_seconds: float = 0.0
    task_type: TaskType = "general"
    judge: JudgeVerdict | None = None
    evidence_feedback: dict | None = None
