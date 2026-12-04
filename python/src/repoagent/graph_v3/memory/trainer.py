"""Serial MemP training runner over JSONL question sets with resume support."""

import json
from collections.abc import Callable
from pathlib import Path

from .models import TaskType


def load_training_questions(path: Path) -> list[dict]:
    items: list[dict] = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            text = raw_line.strip()
            if not text:
                continue
            data = json.loads(text)
            if isinstance(data, str):
                question = data.strip()
                item_id = f"q{line_no}"
                task_type = None
            elif isinstance(data, dict):
                question = str(data.get("question", "")).strip()
                item_id = str(data.get("id") or f"q{line_no}")
                task_type = data.get("task_type")
            else:
                raise ValueError(f"invalid_training_question_line:{line_no}")
            if not question:
                raise ValueError(f"empty_training_question_line:{line_no}")
            items.append(
                {
                    "id": item_id,
                    "question": question,
                    "task_type": task_type,
                }
            )
    return items


def run_training_batch(
    answers,
    questions: list[dict],
    model_factory: Callable[[int, dict], object],
    *,
    limits=None,
    resume: bool = True,
    reference_evidence: tuple[dict[str, list[dict]], dict[str, list[dict]]] | None = None,
    on_progress: Callable[[dict], None] = lambda _event: None,
) -> dict:
    """Run questions sequentially so MemP evolves serially across tasks."""
    memory = answers.memory
    if memory is None:
        raise ValueError("training_requires_memory_service")
    completed_questions: set[str] = set()
    if resume:
        for row in memory.store.list_turn_logs(session_id=answers.session.id):
            if row["execution_status"] == "SUCCEEDED":
                completed_questions.add(row["question"])

    executed = []
    skipped = 0
    for idx, item in enumerate(questions):
        question = item["question"]
        if resume and question in completed_questions:
            skipped += 1
            on_progress(
                {
                    "state": "train_skipped",
                    "id": item["id"],
                    "index": idx + 1,
                    "total": len(questions),
                }
            )
            continue
        model = model_factory(idx, item)
        task_type: TaskType | None = item.get("task_type")
        ref_spans = None
        if reference_evidence is not None:
            by_id, by_question = reference_evidence
            ref_spans = by_id.get(item["id"]) or by_question.get(question)
        result = answers.ask(
            question,
            model,
            limits=limits,
            task_type_hint=task_type,
            reference_spans=ref_spans,
        )
        completed_questions.add(question)
        mem_meta = result.get("memory") or {}
        summary_item = {
            "id": item["id"],
            "turn_id": result["turn_id"],
            "execution_status": result["execution_status"],
            "answer_status": result.get("answer_status"),
            "citation_validation": result.get("citation_validation"),
            "tool_calls": result.get("tool_calls", 0),
            "recalled_count": len(mem_meta.get("recalled") or []),
            "update": mem_meta.get("update"),
        }
        executed.append(summary_item)
        on_progress(
            {
                "state": "train_completed",
                "index": idx + 1,
                "total": len(questions),
                **summary_item,
            }
        )

    return {
        "session_id": answers.session.id,
        "total_questions": len(questions),
        "executed_count": len(executed),
        "skipped_count": skipped,
        "items": executed,
        "stats": memory.store.aggregate_stats(session_id=answers.session.id),
    }
