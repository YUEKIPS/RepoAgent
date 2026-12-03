"""On-demand LLM-as-a-Judge gate for MemP validation and grey-zone evaluation."""

import json

from .llm import MemoryLLM
from .models import JudgeVerdict, QualityGrade, TurnTrajectory

JUDGE_SYSTEM = (
    "你是 RepoAgent graph_v3 代码仓库问答质量裁判。你将收到用户问题、模型最终回答、被实际引用的源码片段，"
    "以及工具调用轨迹摘要。请严格依据提供的源码片段与轨迹评估以下三项（1-5分）："
    "1) completeness：是否完整回答了问题、覆盖关键条件/默认值/异常分支；"
    "2) groundedness：回答结论是否真正由所引用源码支撑（无编造或越界推断）；"
    "3) efficiency：工具调用路径是否紧凑高效——若总工具调用 > 20 次、存在大量未引用 read_lines、"
    "无过滤全仓 find_text 或单段串行 read_lines 导致轮次失控、或非文档题浏览 docs/changelog，"
    "即使答案准确也应评 efficiency <= 2 并将 verdict 设为 friction，避免将低效暴力搜索轨迹存入记忆库。"
    "若回答为 insufficient_evidence，还需判断源码查证是否充分确认仓库确实无对应实现（confirmed_unanswerable）。"
    '只返回 JSON：{"completeness":1-5,"groundedness":1-5,"efficiency":1-5,'
    '"verdict":"pass|friction|fail","critique":"一句具体诊断","confirmed_unanswerable":false}'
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
            "tool_trace": [
                {
                    "tool": step.name,
                    "ok": step.ok,
                    "error": step.error_code,
                    "hit_count": step.hit_count,
                    "evidence_ids": step.evidence_ids,
                }
                for step in trajectory.steps[:20]
            ],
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
