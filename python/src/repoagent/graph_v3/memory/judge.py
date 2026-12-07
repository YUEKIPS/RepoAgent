"""On-demand LLM-as-a-Judge gate for MemP validation and grey-zone evaluation."""

import json

from .desensitize import format_tool_trace
from .llm import MemoryLLM
from .models import JudgeVerdict, QualityGrade, TurnTrajectory

JUDGE_SYSTEM = (
    "You are the quality judge for RepoAgent graph_v3 code-repository Q&A. "
    "You receive the user question, final answer, cited source snippets, and tool trace summary. "
    "Score these three axes strictly from the supplied snippets and trace (1-5): "
    "1) completeness: fully answers the question including key conditions, defaults, exception branches, and (for architecture/component/hierarchy queries) core sibling components and coupled layers; "
    "2) groundedness: every claim is genuinely backed by the cited snippets (no fabrication or misaligned line range); "
    "3) efficiency: compact tool trajectory — explore_behavior opening/focused reuse, find_definitions(include_source=true), following relevant omitted_symbols gaps, repo-wide find_text(output_mode='files'), and batched read_lines are good practice; "
    "if total tool_calls > 20, many uncited reads occur, unscoped repo-wide find_text(output_mode='matches') or serial single-range read_lines inflate rounds, or non-doc questions browse changelogs or unrelated peripheral/test files, "
    "score efficiency <= 2 and set verdict to friction so inefficient brute-force traces are not stored as memories. "
    "If answer_status is insufficient_evidence, also judge whether source checks sufficiently confirmed the repo lacks the feature (confirmed_unanswerable). "
    'Return JSON only (write critique in concise English): {"completeness":1-5,"groundedness":1-5,"efficiency":1-5,'
    '"verdict":"pass|friction|fail","critique":"one specific diagnostic sentence","confirmed_unanswerable":false}'
)


class MemoryJudge:
    def __init__(self, llm: MemoryLLM):
        self.llm = llm

    @staticmethod
    def should_judge(
        trajectory: TurnTrajectory,
        host_grade: QualityGrade,
        *,
        recalled_avg_tools: float | None = None,
    ) -> bool:
        """Layered intervention: judge only build candidates or grey-zone turns."""
        if host_grade == "SKIP":
            return False
        if trajectory.execution_status != "SUCCEEDED":
            return False
        if host_grade == "PASS_HIGH_QUALITY":
            return True
        if trajectory.answer_status == "insufficient_evidence":
            return True
        if host_grade == "PASS_WITH_FRICTION":
            return True
        if (
            recalled_avg_tools is not None
            and recalled_avg_tools > 0
            and trajectory.tool_calls >= max(3, int(recalled_avg_tools * 1.5))
        ):
            return True
        return False

    def evaluate(self, trajectory: TurnTrajectory) -> JudgeVerdict:
        payload = {
            "question": trajectory.question,
            "answer_status": trajectory.answer_status,
            "citation_validation": trajectory.citation_validation,
            "answer": trajectory.answer_text[:4000],
            "limitations": trajectory.limitations,
            "cited_snippets": [
                {
                    "path": item.get("path"),
                    "start_line": item.get("start_line"),
                    "end_line": item.get("end_line"),
                    "text": str(item.get("text", ""))[:1200],
                }
                for item in trajectory.cited_snippets[:8]
            ],
            "tool_trace": format_tool_trace(trajectory, include_evidence_ids=True),
            "repair_rounds": trajectory.repair_rounds,
            "format_retries": trajectory.format_retries,
            "tool_calls": trajectory.tool_calls,
        }
        raw = self.llm.complete_json(
            JUDGE_SYSTEM,
            json.dumps(payload, ensure_ascii=False),
            max_tokens=384,
        )
        verdict = str(raw.get("verdict", "friction")).lower()
        if verdict not in {"pass", "friction", "fail"}:
            verdict = "friction"
        return JudgeVerdict(
            completeness=_clamp_score(raw.get("completeness", 3)),
            groundedness=_clamp_score(raw.get("groundedness", 3)),
            efficiency=_clamp_score(raw.get("efficiency", 3)),
            verdict=verdict,
            critique=str(raw.get("critique", "")).strip()[:500],
            confirmed_unanswerable=bool(raw.get("confirmed_unanswerable", False)),
            judge_model=self.llm.model_id,
        )


def _clamp_score(value) -> int:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return 3
    return max(1, min(5, score))
