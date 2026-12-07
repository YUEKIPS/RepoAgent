"""MemP Update: host validation gate, on-demand judge, credit-assigned adjustment, and pruning."""

import json

from .builder import MemoryBuilder, resolve_target_scopes
from .desensitize import (
    desensitize_entry,
    extract_trajectory_identifiers,
    format_tool_trace,
)
from .judge import MemoryJudge
from .llm import MemoryLLM
from .models import (
    MemoryConfig,
    MemoryEntry,
    QualityGrade,
    TurnTrajectory,
    utc_now,
)
from .store import MemoryStore

ADJUST_SYSTEM = (
    "You are the failure-reflection and in-place revision engine for RepoAgent graph_v3 Procedural Memory (MemP). "
    "You receive recalled procedural memories, the user question, actual tool trace, and failure/friction reasons "
    "(common patterns: unscoped repo-wide find_text(output_mode='matches') instead of output_mode='files' or path-scoped matches, serial single-range read_lines instead of batched/parallel reads, "
    "skipping explore_behavior opening or focused reuse, using 2-hop find_definitions + read_lines instead of find_definitions(include_source=true), "
    "ignoring omitted_symbols gaps for skipped same-file methods/sibling classes, skipping find_definitions->query_relations static graph traversal, "
    "browsing changelogs or chasing unverified peripheral files on non-doc tasks, misaligned read_lines ranges, missing/unknown evidence IDs, or repair rounds). "
    "First perform strict Credit Assignment: select ONLY the responsible memory_id(s) that genuinely contributed to this failure/friction; "
    "do NOT modify innocent or off-topic memories. Then output a concise revised ENGLISH script and ONE concrete, tool/argument-level anti_pattern (no vague platitudes). "
    "NEVER write rigid call-count caps (such as 'at most 1 find_text' or 'cap at 2 find_definitions rounds') that risk premature stopping or incomplete answers; "
    "instead prescribe scoping by path/language, find_definitions(include_source=true), batching read_lines, following relevant omitted_symbols, verifying exact definition line anchors before citing, and switching tools after an empty hit. "
    "When optional anonymized evidence_feedback is present: treat 'missed_core_evidence' as under-exploration/premature stopping (strengthen explore_behavior opening/focused reuse, find_definitions(include_source=true), following omitted_symbols for skipped sibling classes/methods, and query_relations for coupled hierarchies rather than restricting steps), "
    "and treat 'low_evidence_precision' / 'slow_core_discovery' / 'high_wasted_calls' as unfocused wandering (strengthen explore_behavior opening, scoped find_text, and batched read_lines; avoid unverified peripheral files). "
    "Strict abstraction & anti-drift for scope=='global' memories: NEVER include repository names, file paths, line numbers, symbol_ids, evidence IDs, "
    "repo-specific class/method/function/parameter names, OR source-domain nouns from the failing question (such as cache-clear, builder, stub plugin, mock registry, raster, SQL dialect). "
    "NEVER overwrite a global memory's core topic with the failing question's domain or bake negative conclusions ('confirm no X exists') into scripts or anti_patterns; "
    "keep the original global script topic intact and focus on adding ONE strictly domain-agnostic, tool/argument-level anti_pattern. "
    "For scope=='repo' memories, concrete relative file paths and symbol names from this repository may be kept (still NEVER line numbers, symbol_ids, or evidence IDs). "
    'Return JSON only (write ALL text strictly in concise English): {"revisions":[{"memory_id":"...","reason":"...","script":["..."],'
    '"add_anti_pattern":"..."}]}'
)


def grade_trajectory(trajectory: TurnTrajectory) -> tuple[QualityGrade, list[str]]:
    """Deterministic host quality gate before any LLM judge or memory write."""
    if trajectory.execution_status == "CANCELLED":
        return "SKIP", ["cancelled"]
    reasons: list[str] = []
    if trajectory.execution_status != "SUCCEEDED":
        reasons.append(f"execution_failed:{trajectory.error or trajectory.execution_status}")
        return "FAIL", reasons
    if trajectory.answer_status == "insufficient_evidence":
        reasons.append("insufficient_evidence")
        if trajectory.tool_calls == 0:
            reasons.append("no_tool_evidence")
        return "FAIL", reasons
    if trajectory.citation_validation == "partial":
        reasons.append("partial_citations")
    if trajectory.repair_rounds > 0:
        reasons.append(f"repair_rounds:{trajectory.repair_rounds}")
    if trajectory.format_retries >= 2 or (
        trajectory.format_retries > 0 and trajectory.citation_validation != "complete"
    ):
        reasons.append(f"format_retries:{trajectory.format_retries}")
    if trajectory.tool_calls == 0:
        reasons.append("no_tool_evidence")
    if (
        trajectory.max_tool_calls is not None
        and trajectory.max_tool_calls > 0
        and trajectory.tool_calls >= trajectory.max_tool_calls
    ):
        reasons.append("tool_budget_pressure")
    elif trajectory.max_tool_calls is None and trajectory.tool_calls > 20:
        reasons.append(f"excessive_tool_calls:{trajectory.tool_calls}")
    if trajectory.steps:
        empty_or_failed = sum(
            1
            for step in trajectory.steps
            if (not step.ok) or (step.hit_count is not None and step.hit_count <= 0)
        )
        if empty_or_failed >= 4:
            reasons.append(f"repeated_empty_or_failed_calls:{empty_or_failed}")
        cited_ids = set(trajectory.cited_evidence_ids)
        read_steps = [
            step
            for step in trajectory.steps
            if step.ok
            and (
                step.name == "read_lines"
                or (step.name == "find_definitions" and bool(step.evidence_ids))
            )
        ]
        if cited_ids and len(read_steps) >= 6:
            uncited_reads = sum(
                1 for step in read_steps if not (set(step.evidence_ids) & cited_ids)
            )
            if uncited_reads / len(read_steps) > 0.6:
                reasons.append(f"high_uncited_read_ratio:{uncited_reads}/{len(read_steps)}")
    if trajectory.citation_validation == "partial" or trajectory.tool_calls == 0:
        return "FAIL", reasons
    ev_fb = trajectory.evidence_feedback or {}
    ev_diag = [str(tag) for tag in (ev_fb.get("diagnosis") or []) if tag]
    if ev_diag:
        for tag in ev_diag:
            if tag not in reasons:
                reasons.append(f"evidence:{tag}")
        if "missed_core_evidence" in ev_diag:
            return "FAIL", reasons
    if reasons:
        return "PASS_WITH_FRICTION", reasons
    if trajectory.citation_validation == "complete":
        return "PASS_HIGH_QUALITY", []
    return "PASS_WITH_FRICTION", ["missing_complete_citations"]


def should_deprecate(entry: MemoryEntry, config: MemoryConfig) -> bool:
    if entry.status != "active":
        return False
    if entry.stats.hits < config.prune_min_hits:
        return False
    return entry.stats.effective_fail_rate > config.prune_max_fail_rate


class MemoryUpdater:
    def __init__(
        self,
        store: MemoryStore,
        *,
        embedder=None,
        llm: MemoryLLM | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.builder = MemoryBuilder(store, embedder=embedder, llm=llm)
        self.judge = MemoryJudge(llm) if llm is not None else None

    def process_trajectory(
        self,
        trajectory: TurnTrajectory,
        *,
        config: MemoryConfig,
        dry_run: bool = False,
        allow_unanswerable_build: bool = False,
    ) -> dict:
        host_grade, reasons = grade_trajectory(trajectory)
        if host_grade == "SKIP":
            return {
                "grade": host_grade,
                "reasons": reasons,
                "actions": [],
                "pruned": [],
                "dry_run": dry_run,
            }

        recalled_entries = self._load_recalled_entries(trajectory)
        recalled_avg_tools = (
            sum(e.stats.avg_tool_calls for e in recalled_entries if e.stats.hits > 0)
            / max(1, sum(1 for e in recalled_entries if e.stats.hits > 0))
            if any(e.stats.hits > 0 for e in recalled_entries)
            else None
        )

        # Layered on-demand LLM-as-a-Judge.
        effective_grade = host_grade
        judge_verdict = trajectory.judge
        if (
            config.use_judge
            and self.judge is not None
            and judge_verdict is None
            and self.judge.should_judge(
                trajectory, host_grade, recalled_avg_tools=recalled_avg_tools
            )
        ):
            try:
                judge_verdict = self.judge.evaluate(trajectory)
                trajectory.judge = judge_verdict
            except Exception as error:
                reasons.append(f"judge_error:{type(error).__name__}")

        build_unanswerable = False
        if judge_verdict is not None:
            if (
                trajectory.answer_status == "insufficient_evidence"
                and judge_verdict.confirmed_unanswerable
                and judge_verdict.verdict == "pass"
            ):
                effective_grade = "PASS_HIGH_QUALITY"
                build_unanswerable = True
            elif judge_verdict.verdict == "fail":
                effective_grade = "FAIL"
                reasons.append(f"judge_fail:{judge_verdict.critique or 'low_quality'}")
            elif judge_verdict.verdict == "friction" and effective_grade == "PASS_HIGH_QUALITY":
                effective_grade = "PASS_WITH_FRICTION"
                reasons.append(f"judge_friction:{judge_verdict.critique or 'inefficient'}")
        elif allow_unanswerable_build and trajectory.answer_status == "insufficient_evidence":
            effective_grade = "PASS_HIGH_QUALITY"
            build_unanswerable = True

        # Update rolling stats on all recalled memories.
        pruned: list[str] = []
        updated_recalled: list[MemoryEntry] = []
        for entry in recalled_entries:
            updated = self._apply_stats(entry, trajectory, effective_grade)
            if should_deprecate(updated, config):
                pruned.append(updated.memory_id)
                if not dry_run:
                    self.store.save_entry(updated)
                    self.store.set_status(
                        updated.memory_id,
                        "deprecated",
                        reason=(
                            f"auto_prune(hits={updated.stats.hits},"
                            f"fail_rate={updated.stats.effective_fail_rate:.2f})"
                        ),
                        turn_id=trajectory.turn_id,
                    )
                    updated = updated.model_copy(update={"status": "deprecated"})
            elif not dry_run:
                self.store.save_entry(updated)
            updated_recalled.append(updated)

        actions: list[dict] = []
        if config.update == "stats":
            return {
                "grade": effective_grade,
                "host_grade": host_grade,
                "reasons": reasons,
                "judge": judge_verdict.model_dump(mode="json") if judge_verdict else None,
                "actions": [{"action": "stats_only", "updated": len(updated_recalled)}],
                "pruned": pruned,
                "dry_run": dry_run,
            }

        # Routing matrix (D-05 / D-09 / D-10 / D-11).
        if effective_grade == "PASS_HIGH_QUALITY":
            score_by_id = {
                str(item.get("memory_id")): float(item.get("score", 0.0))
                for item in trajectory.recalled_memories
                if isinstance(item, dict) and item.get("memory_id")
            }

            def _strongly_covered(entry_scope: str) -> bool:
                for entry in updated_recalled:
                    if entry.scope != entry_scope:
                        continue
                    if entry_scope == "repo" and entry.repo_key != trajectory.repo_key:
                        continue
                    if (
                        entry.task_type == trajectory.task_type
                        and score_by_id.get(entry.memory_id, 0.0) >= 0.72
                    ):
                        return True
                return False

            desired_scopes = resolve_target_scopes(trajectory, config.scope)
            missing_scopes = [
                sc for sc in desired_scopes if not _strongly_covered(sc)
            ]
            # D-11: skip unanswerable unless confirmed by judge or explicit offline audit.
            if trajectory.answer_status == "insufficient_evidence" and not build_unanswerable:
                actions.append({"action": "skip_unconfirmed_unanswerable"})
            elif missing_scopes:
                built = self.builder.build_and_upsert(
                    trajectory,
                    config=config,
                    task_type_override="unanswerable" if build_unanswerable else None,
                    target_scopes_override=missing_scopes,
                    dry_run=dry_run,
                )
                actions.extend(built)
            else:
                actions.append(
                    {
                        "action": "reinforce_recalled",
                        "memory_ids": [entry.memory_id for entry in updated_recalled],
                    }
                )
        elif (
            config.update == "adjustment"
            and recalled_entries
            and effective_grade in {"FAIL", "PASS_WITH_FRICTION"}
        ):
            match_score_by_id: dict[str, float] = {}
            for item in trajectory.recalled_memories:
                if not isinstance(item, dict) or not item.get("memory_id"):
                    continue
                mid = str(item["memory_id"])
                if item.get("avefact_score") is not None:
                    match_score_by_id[mid] = float(item["avefact_score"])
                elif item.get("score") is not None:
                    match_score_by_id[mid] = float(item["score"])
            min_adjust = max(config.vector_min_score, config.adjust_min_score)
            active_recalled = [
                e
                for e in updated_recalled
                if e.status == "active"
                and (
                    e.memory_id not in match_score_by_id
                    or match_score_by_id[e.memory_id] >= min_adjust
                )
            ]
            if active_recalled:
                adjusted = self._adjust_recalled(
                    active_recalled,
                    trajectory,
                    reasons=reasons,
                    config=config,
                    dry_run=dry_run,
                )
                actions.extend(adjusted)
        elif (
            effective_grade == "PASS_WITH_FRICTION"
            and not recalled_entries
            and trajectory.citation_validation == "complete"
            and trajectory.answer_status != "insufficient_evidence"
            and isinstance(trajectory.evidence_feedback, dict)
            and float(trajectory.evidence_feedback.get("trace_score", 0.0)) >= 65.0
            and float(trajectory.evidence_feedback.get("primary_hit_rate", 0.0)) >= 0.75
            and float(trajectory.evidence_feedback.get("weighted_recall_read", 0.0)) >= 0.65
        ):
            # Unseen archetype with strong verified evidence coverage: compact_trajectory()
            # strips uncited detours so we preserve high-value archetypes rather than discarding them.
            built = self.builder.build_and_upsert(
                trajectory,
                config=config,
                dry_run=dry_run,
            )
            actions.extend(built)
        else:
            actions.append({"action": "validation_rejected", "grade": effective_grade})

        return {
            "grade": effective_grade,
            "host_grade": host_grade,
            "reasons": reasons,
            "judge": judge_verdict.model_dump(mode="json") if judge_verdict else None,
            "actions": actions,
            "pruned": pruned,
            "dry_run": dry_run,
        }

    def prune_all(self, config: MemoryConfig, *, dry_run: bool = False) -> list[dict]:
        pruned = []
        for entry in self.store.list_entries(status="active"):
            if should_deprecate(entry, config):
                if not dry_run:
                    self.store.set_status(
                        entry.memory_id,
                        "deprecated",
                        reason=(
                            f"cli_prune(hits={entry.stats.hits},"
                            f"fail_rate={entry.stats.effective_fail_rate:.2f})"
                        ),
                    )
                pruned.append(
                    {
                        "memory_id": entry.memory_id,
                        "title": entry.title,
                        "hits": entry.stats.hits,
                        "effective_fail_rate": round(entry.stats.effective_fail_rate, 4),
                        "dry_run": dry_run,
                    }
                )
        return pruned

    def _load_recalled_entries(self, trajectory: TurnTrajectory) -> list[MemoryEntry]:
        entries = []
        for item in trajectory.recalled_memories:
            memory_id = item.get("memory_id")
            if not memory_id:
                continue
            entry = self.store.get_entry(memory_id)
            if entry is not None:
                entries.append(entry)
        return entries

    @staticmethod
    def _apply_stats(
        entry: MemoryEntry, trajectory: TurnTrajectory, grade: QualityGrade
    ) -> MemoryEntry:
        stats = entry.stats.model_copy()
        prev_hits = stats.hits
        stats.hits += 1
        if grade == "PASS_HIGH_QUALITY":
            stats.successes += 1
        elif grade == "PASS_WITH_FRICTION":
            stats.repairs += 1
        elif grade == "FAIL":
            stats.failures += 1
        total_tokens = trajectory.input_tokens + trajectory.output_tokens
        stats.avg_tool_calls = round(
            (stats.avg_tool_calls * prev_hits + trajectory.tool_calls) / stats.hits, 3
        )
        stats.avg_total_tokens = round(
            (stats.avg_total_tokens * prev_hits + total_tokens) / stats.hits, 1
        )
        stats.last_used_at = utc_now()
        return entry.model_copy(update={"stats": stats, "updated_at": utc_now()})

    def _adjust_recalled(
        self,
        recalled: list[MemoryEntry],
        trajectory: TurnTrajectory,
        *,
        reasons: list[str],
        config: MemoryConfig,
        dry_run: bool,
    ) -> list[dict]:
        revisions_plan = None
        if self.llm is not None:
            revisions_plan = self._reflect_with_llm(recalled, trajectory, reasons)
        if not revisions_plan:
            # D-10 deterministic fallback: revise only Top-1 recalled entry.
            revisions_plan = [self._fallback_revision(recalled[0], trajectory, reasons)]

        by_id = {entry.memory_id: entry for entry in recalled}
        results = []
        for plan in revisions_plan:
            memory_id = plan.get("memory_id")
            target = by_id.get(memory_id)
            if target is None:
                continue
            before = target.model_dump(mode="json")
            # For global memories, preserve the original script to structurally prevent cross-topic
            # domain drift during adjustment; refine via strictly tool-level anti_patterns instead.
            if target.scope == "global":
                new_script = list(target.script)
            else:
                new_script = [
                    str(s).strip()
                    for s in (plan.get("script") or target.script)
                    if str(s).strip()
                ][:6] or target.script
            anti = list(target.anti_patterns)
            added_anti = str(plan.get("add_anti_pattern", "")).strip()
            if added_anti and added_anti not in anti:
                anti.append(added_anti)
            anti = anti[-config.max_anti_patterns :]
            if target.scope == "global" and anti == target.anti_patterns:
                continue
            revised = desensitize_entry(
                target.model_copy(
                    update={
                        "script": new_script,
                        "anti_patterns": anti,
                        "source_model": self.llm.model_id
                        if self.llm is not None
                        else target.source_model,
                        "version": target.version + 1,
                        "updated_at": utc_now(),
                    }
                ),
                source_repo_key=trajectory.repo_key,
                extra_identifiers=(
                    extract_trajectory_identifiers(trajectory)
                    if target.scope == "global"
                    else None
                ),
            )
            reason = str(plan.get("reason", "")).strip() or "; ".join(reasons) or "adjustment"
            if not dry_run:
                vecs, eid = self.builder._embed_facts(revised.key_facts)
                self.store.save_entry(revised, fact_vectors=vecs, embedder_id=eid)
                self.store.record_revision(
                    memory_id=revised.memory_id,
                    version=revised.version,
                    action="adjust",
                    turn_id=trajectory.turn_id,
                    reason=reason,
                    before=before,
                    after=revised.model_dump(mode="json"),
                )
            results.append(
                {
                    "action": "adjust",
                    "memory_id": revised.memory_id,
                    "version": revised.version,
                    "reason": reason,
                    "dry_run": dry_run,
                    "entry": revised.model_dump(mode="json") if dry_run else None,
                }
            )
        return results

    def _reflect_with_llm(
        self,
        recalled: list[MemoryEntry],
        trajectory: TurnTrajectory,
        reasons: list[str],
    ) -> list[dict] | None:
        payload = {
            "question": trajectory.question,
            "failure_or_friction_reasons": reasons,
            "initial_citation_issues": trajectory.initial_issues,
            "judge_critique": trajectory.judge.critique if trajectory.judge else "",
            "tool_calls_total": trajectory.tool_calls,
            "max_tool_calls": trajectory.max_tool_calls,
            "tool_trace": format_tool_trace(trajectory),
            "recalled_memories": [
                {
                    "memory_id": entry.memory_id,
                    "scope": entry.scope,
                    "title": entry.title,
                    "script": entry.script,
                    "anti_patterns": entry.anti_patterns,
                }
                for entry in recalled
            ],
        }
        if trajectory.evidence_feedback:
            payload["evidence_feedback"] = trajectory.evidence_feedback
        try:
            raw = self.llm.complete_json(
                ADJUST_SYSTEM,
                json.dumps(payload, ensure_ascii=False),
                max_tokens=768,
            )
        except Exception:
            return None
        revisions = raw.get("revisions")
        if not isinstance(revisions, list):
            return None
        return [item for item in revisions if isinstance(item, dict) and item.get("memory_id")]

    @staticmethod
    def _fallback_revision(
        target: MemoryEntry, trajectory: TurnTrajectory, reasons: list[str]
    ) -> dict:
        issue_codes = sorted(set(trajectory.initial_issues.values()))
        if "unknown_evidence_id" in issue_codes:
            tip = "Never emit evidence_ids absent from the latest host_control allowed_source_evidence_ids list; verify each ID before answering."
        elif "missing_paragraph_evidence" in issue_codes or "partial_citations" in reasons:
            tip = "Bind every answer paragraph to valid evidence_ids returned by read_lines or explore_behavior in this turn; record unsupported gaps in limitations."
        elif "evidence:missed_core_evidence" in reasons:
            tip = "Do not stop after reading only a surface entry; trace core definitions and cross-module callers via explore_behavior and query_relations before answering."
        elif "evidence:low_evidence_precision" in reasons or "evidence:slow_core_discovery" in reasons:
            tip = "Open with explore_behavior or scoped find_definitions to reach core symbols early instead of browsing unrelated files."
        elif "tool_budget_pressure" in reasons:
            tip = "Stop and answer once target definitions and branch/error paths are verified; avoid redundant reads or unrelated call chains."
        elif "insufficient_evidence" in reasons:
            tip = "If initial lookup misses, broaden explore_behavior keywords or run scoped find_text/list_files before concluding insufficient_evidence."
        else:
            tip = f"Avoid recurring friction ({', '.join(reasons[:2]) or 'execution_friction'}) by verifying exact symbol line anchors before batched read_lines."
        return {
            "memory_id": target.memory_id,
            "reason": "; ".join(reasons) or "deterministic_adjustment",
            "script": target.script,
            "add_anti_pattern": tip,
        }
