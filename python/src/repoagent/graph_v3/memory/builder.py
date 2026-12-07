"""MemP Build (Proceduralization): citation-anchored compaction, distillation, and dedup."""

import json
from uuid import uuid4

from repoagent.graph_v3.index import json_text

from .desensitize import (
    TASK_FACT_LABELS,
    desensitize_arguments,
    desensitize_entry,
    extract_heuristic_factors,
    extract_trajectory_identifiers,
    has_repo_specific_structure,
    infer_task_type,
)
from .llm import MemoryLLM
from .models import (
    EntryScope,
    MemoryConfig,
    MemoryEntry,
    MemoryScope,
    TaskType,
    ToolStepSummary,
    TrajectoryStep,
    TurnTrajectory,
    utc_now,
)
from .retrieve import MemoryRetriever, avefact_similarity
from .store import MemoryStore

BUILD_SYSTEM = (
    "You are the Procedural Memory (MemP) distiller for RepoAgent graph_v3. "
    "Distill a high-quality repository Q&A trajectory into a reusable ENGLISH Proceduralization "
    "(high-level abstract script + minimal optimal tool skeleton). "
    "Normalize into best-practice v1.3 tool usage instead of copying detours: "
    "- explore_behavior(question, keywords?, path?, symbol_ids?): first choice for open mechanism/unknown-entry/cross-file questions (skip blind list_files opening); returns candidate definitions, 2-hop out + 1-hop in relations, cited E# source windows, and omitted_symbols gap markers in one call (no symbol_id required first); repeat calls with path/symbol_ids automatically use compact focused mode (16 KiB, seen-line dedup); avoid chasing unverified peripheral files; "
    "- list_files(path?, pattern?, language?, depth?): confirm module layout only when directory structure is genuinely unclear; "
    "- find_definitions(name? | path | path+line, include_source?): pass include_source=true on named symbol or path+line lookups to retrieve definition, symbol_id, cited E# source body, and compact relations_summary in one call (avoiding a separate read_lines hop); use path-only for a file outline; "
    "- query_relations(symbol_id, target_id?, direction=in|out, kinds?, max_depth?): immediately after getting symbol_id for callers/callees/inheritance/imports (out=callees/base classes, in=callers/subclasses), trace static graph relations before reading multiple files; "
    "- find_text(text, path?, language?, regex?, case_sensitive?, output_mode=matches|files): use output_mode='files' (optionally with regex=true) for low-cost repo-wide file coverage, or path-scoped 'matches' for exact lines; "
    "- read_lines(ranges=[...]): batch up to 8 target ranges (36 KB total) to obtain citable E# evidence IDs, next_cursor, and omitted_symbols (named skipped methods/classes in the same file); follow up on relevant omitted_symbols instead of stopping early; issue independent tool calls in parallel in one turn when possible. "
    "Requirements (write ALL output text strictly in concise English): "
    "1) script: 3-6 concise steps stating optimal tool order, parallel/batched verification of branches/defaults/exceptions, checking omitted_symbols for skipped same-file methods/classes, and a task-appropriate completion criterion — keep narrow localization/single-path scripts crisp, while for architecture/component/hierarchy (cross_layer) scripts explicitly verify core sibling components, coupled hierarchies, and key config/exception handlers before finishing (skip changelogs on non-doc questions; read tests only when behavior or precedence is unclear from implementation source alone); "
    "2) key_facts: 3-6 concise English retrieval phrases capturing reusable cross-repo software architecture archetypes (e.g., layered dispatch/middleware pipeline, config/flag precedence, inheritance/lifecycle cleanup, packaging/build metadata), NOT narrow single-question surface shells, repo names, or stopwords; "
    "3) trajectory_exemplar: 1-5 minimal optimal tool steps (prefer find_definitions(include_source=true) over 2-hop def+read, merge serial read_lines into batched calls, scope find_text); "
    "4) Strict abstraction & de-domainization when target_scope=='global': generalize title, key_facts, script, and trajectory_exemplar into reusable cross-repo STRUCTURAL investigation archetypes "
    "(e.g., config/precedence resolution, cross-process/async lifecycle coordination, decorator/middleware dispatch chain, plugin/backend registry discovery, conditional packaging/dependency rules, inheritance/mixin specialization, lazy/cached state invalidation, expression/parser evaluation, CI workflow coordination, resource cleanup verification). "
    "NEVER keep repository names, file paths, line numbers, symbol_ids, evidence IDs, repo-specific class/method/function/parameter/config identifiers, "
    "OR narrow source-domain role nouns that do not generalize across codebases (such as builder classes, stub plugin, mock registry, URL matcher, cache-clear, raster/CRS, labeled array coordinates, SQL dialect, image format, test tags, progress bar; replace them with neutral placeholders: <target_subsystem>, <base_interface>, <registry>, <handler>, <config_source>, <lifecycle_hook>, <flag_param>, <module_dir>). "
    "NEVER encode source-task conclusions or negative assertions into title, key_facts, or script (e.g., NEVER 'Explaining absence of X', 'confirm no X exists', or 'verify X does not happen'); ALWAYS phrase neutrally as open verification ('verify whether <mechanism> exists, how it is triggered/guarded, and what edge cases apply'); "
    "5) Concrete repo landmarks when target_scope=='repo': DO preserve verified relative file paths (e.g., pkg/sub/file.py), module directories, and key class/function/config symbol names in title, key_facts, script, and trajectory_exemplar so future questions on the same repo jump straight to the right subsystem (still NEVER include line numbers, 64-hex symbol_ids, or E# evidence IDs). "
    'Return JSON only: {"title":"...","task_type":"location|flow|exception|cross_layer|unanswerable|general",'
    '"key_facts":["..."],"script":["..."],'
    '"trajectory_exemplar":[{"step":1,"tool":"...","args_template":{},"goal":"..."}]}'
)

TOOL_GOAL_DEFAULTS = {
    "list_files": "Confirm candidate module directories and narrow search scope",
    "find_text": "Locate source lines by scoped error message, flag, or config literal",
    "find_definitions": "Locate target symbol definition, symbol_id, and inline source/relations (include_source=true)",
    "query_relations": "Trace callers, callees, inheritance, or imports along the static graph",
    "read_lines": "Batch-read target source ranges and inspect omitted_symbols for skipped methods/branches",
    "explore_behavior": "Retrieve candidate entry definitions, 2-hop relations, cited source windows, and omitted_symbols",
}


def _step_input_paths(step: ToolStepSummary) -> set[str]:
    args = step.arguments or {}
    paths: set[str] = set()
    if isinstance(args.get("path"), str) and args["path"]:
        paths.add(args["path"])
    for item in args.get("ranges") or []:
        if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]:
            paths.add(item["path"])
    return paths


def _step_input_symbols(step: ToolStepSummary) -> set[str]:
    args = step.arguments or {}
    symbols: set[str] = set()
    for key in ("symbol_id", "target_id"):
        val = args.get(key)
        if isinstance(val, str) and val:
            symbols.add(val)
    for item in args.get("symbol_ids") or []:
        if isinstance(item, str) and item:
            symbols.add(item)
    return symbols


def _fold_consecutive_steps(
    steps: list[ToolStepSummary], *, terminal_call_ids: set[str] | None = None
) -> list[ToolStepSummary]:
    terminal = terminal_call_ids or set()
    folded: list[ToolStepSummary] = []
    for step in steps:
        if folded:
            prev = folded[-1]
            # Collapse consecutive read_lines touching the exact same path set.
            if (
                step.name == "read_lines"
                and prev.name == "read_lines"
                and _step_input_paths(step)
                and _step_input_paths(step) == _step_input_paths(prev)
            ):
                continue
            # Collapse consecutive non-terminal same-tool navigation bursts (e.g. 6x find_text).
            if (
                step.name == prev.name
                and step.name != "read_lines"
                and step.call_id not in terminal
                and prev.call_id not in terminal
            ):
                continue
        folded.append(step)
    return folded


def _cap_compacted_steps(
    folded: list[ToolStepSummary],
    *,
    terminal_call_ids: set[str],
    max_steps: int = 6,
) -> list[ToolStepSummary]:
    if len(folded) <= max_steps:
        return folded
    if not terminal_call_ids:
        return folded[-max_steps:]

    nav_indices = [
        idx for idx, step in enumerate(folded) if step.call_id not in terminal_call_ids
    ]
    term_indices = [
        idx for idx, step in enumerate(folded) if step.call_id in terminal_call_ids
    ]
    # Guarantee terminal evidence steps are never crowded out by late navigation bursts.
    term_quota = min(len(term_indices), max(2, max_steps // 2))
    nav_quota = max_steps - term_quota
    chosen = set(term_indices[-term_quota:])
    if nav_quota > 0 and nav_indices:
        # Prefer early/opening navigation anchors plus most recent bridge step.
        if len(nav_indices) <= nav_quota:
            chosen.update(nav_indices)
        elif nav_quota == 1:
            chosen.add(nav_indices[0])
        else:
            chosen.update(nav_indices[: nav_quota - 1])
            chosen.add(nav_indices[-1])
    if len(chosen) < max_steps:
        for idx in reversed(term_indices):
            if idx not in chosen:
                chosen.add(idx)
                if len(chosen) == max_steps:
                    break
    return [folded[idx] for idx in sorted(chosen)]


def compact_trajectory(trajectory: TurnTrajectory) -> list[ToolStepSummary]:
    """Backward causal slicing from final citations over (evidence_id, path, symbol_id)."""
    ok_dedup: list[ToolStepSummary] = []
    seen_sigs = set()
    for step in trajectory.steps:
        if not step.ok:
            continue
        sig = (step.name, json_text(step.arguments))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        ok_dedup.append(step)

    if not ok_dedup:
        return []

    cited = set(trajectory.cited_evidence_ids)
    terminal_indices = {
        idx
        for idx, step in enumerate(ok_dedup)
        if cited and (set(step.evidence_ids) & cited)
    }
    terminal_call_ids = {ok_dedup[idx].call_id for idx in terminal_indices}

    if not terminal_indices:
        # Unanswerable / citation-less fallback: keep informative non-empty steps.
        kept = [
            step
            for step in ok_dedup
            if step.hit_count is None or step.hit_count > 0 or step.name != "read_lines"
        ]
        folded = _fold_consecutive_steps(kept or ok_dedup)
        return folded[-6:]

    needed_paths: set[str] = {
        str(item["path"])
        for item in trajectory.cited_snippets
        if isinstance(item, dict) and item.get("path")
    }
    needed_symbols: set[str] = set()
    selected_indices: set[int] = set()

    for idx in range(len(ok_dedup) - 1, -1, -1):
        step = ok_dedup[idx]
        if idx in terminal_indices:
            selected_indices.add(idx)
            needed_paths.update(_step_input_paths(step))
            needed_paths.update(step.output_paths)
            needed_symbols.update(_step_input_symbols(step))
            continue

        if step.name == "read_lines":
            # Drop uncited read_lines calls.
            continue

        has_anchors = bool(step.output_paths or step.output_symbol_ids)
        if has_anchors:
            path_hit = bool(needed_paths and (set(step.output_paths) & needed_paths))
            sym_hit = bool(needed_symbols and (set(step.output_symbol_ids) & needed_symbols))
            if not (path_hit or sym_hit):
                continue
        else:
            # Backward compatibility when step has no recorded output anchors.
            if step.hit_count is not None and step.hit_count <= 0:
                continue

        selected_indices.add(idx)
        needed_symbols.update(_step_input_symbols(step))
        needed_paths.update(_step_input_paths(step))

    ordered = [ok_dedup[idx] for idx in sorted(selected_indices)]
    folded = _fold_consecutive_steps(ordered, terminal_call_ids=terminal_call_ids)
    return _cap_compacted_steps(folded, terminal_call_ids=terminal_call_ids, max_steps=6)


def resolve_target_scopes(
    trajectory: TurnTrajectory, scope: MemoryScope
) -> list[EntryScope]:
    if scope == "global":
        return ["global"]
    if scope == "repo":
        return ["repo"]
    # D-09: layered defaults to global; also writes repo if trajectory spans repo-specific structure.
    targets: list[EntryScope] = ["global"]
    if trajectory.repo_key and trajectory.repo_key != "unknown" and has_repo_specific_structure(trajectory):
        targets.append("repo")
    return targets


class MemoryBuilder:
    def __init__(self, store: MemoryStore, *, embedder=None, llm: MemoryLLM | None = None):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.retriever = MemoryRetriever(store, embedder=embedder)

    def distill(
        self,
        trajectory: TurnTrajectory,
        *,
        entry_scope: EntryScope,
        task_type_override: TaskType | None = None,
    ) -> MemoryEntry:
        compacted = compact_trajectory(trajectory)
        task_type = task_type_override or trajectory.task_type or infer_task_type(trajectory.question)
        extra_idents = (
            extract_trajectory_identifiers(trajectory)
            if entry_scope == "global"
            else None
        )
        if self.llm is not None:
            entry = self._distill_with_llm(
                trajectory, compacted, entry_scope=entry_scope, task_type=task_type
            )
            if entry is not None:
                return desensitize_entry(
                    entry,
                    source_repo_key=trajectory.repo_key,
                    extra_identifiers=extra_idents,
                )
        return desensitize_entry(
            self._distill_deterministic(
                trajectory, compacted, entry_scope=entry_scope, task_type=task_type
            ),
            source_repo_key=trajectory.repo_key,
            extra_identifiers=extra_idents,
        )

    def _distill_with_llm(
        self,
        trajectory: TurnTrajectory,
        compacted: list[ToolStepSummary],
        *,
        entry_scope: EntryScope,
        task_type: TaskType,
    ) -> MemoryEntry | None:
        payload = {
            "target_scope": entry_scope,
            "task_type_hint": task_type,
            "question": trajectory.question,
            "answer_status": trajectory.answer_status,
            "compacted_steps": [
                {
                    "step": idx,
                    "tool": step.name,
                    "args": desensitize_arguments(
                        step.name, step.arguments, scope=entry_scope
                    ),
                    "contributed_citation": bool(
                        set(step.evidence_ids) & set(trajectory.cited_evidence_ids)
                    ),
                }
                for idx, step in enumerate(compacted, start=1)
            ],
            "tool_calls_total": trajectory.tool_calls,
        }
        if entry_scope == "repo":
            cited_files = sorted(
                {
                    str(item["path"])
                    for item in trajectory.cited_snippets
                    if isinstance(item, dict) and item.get("path")
                }
            )
            if cited_files:
                payload["cited_files"] = cited_files[:12]
        try:
            raw = self.llm.complete_json(
                BUILD_SYSTEM,
                json.dumps(payload, ensure_ascii=False),
                max_tokens=768,
            )
        except Exception:
            return None

        resolved_type = raw.get("task_type", task_type)
        if resolved_type not in {
            "location", "flow", "exception", "cross_layer", "unanswerable", "general"
        }:
            resolved_type = task_type
        title = str(raw.get("title", "")).strip() or TASK_FACT_LABELS[resolved_type]
        key_facts = [
            str(item).strip()
            for item in (raw.get("key_facts") or [])
            if str(item).strip()
        ][:6]
        script = [
            str(item).strip()
            for item in (raw.get("script") or [])
            if str(item).strip()
        ][:6]
        exemplar: list[TrajectoryStep] = []
        for idx, item in enumerate(raw.get("trajectory_exemplar") or [], start=1):
            if not isinstance(item, dict) or not item.get("tool"):
                continue
            tool_name = str(item["tool"])
            if tool_name not in TOOL_GOAL_DEFAULTS:
                continue
            exemplar.append(
                TrajectoryStep(
                    step=idx,
                    tool=tool_name,
                    args_template=item.get("args_template")
                    if isinstance(item.get("args_template"), dict)
                    else {},
                    goal=str(item.get("goal", "")).strip() or TOOL_GOAL_DEFAULTS[tool_name],
                )
            )
        if not script:
            return None
        if not exemplar:
            exemplar = _deterministic_exemplar(compacted, entry_scope)
        if not key_facts:
            key_facts = extract_heuristic_factors(
                trajectory.question,
                resolved_type,
                exclude_repo_key=trajectory.repo_key if entry_scope == "global" else None,
            )
        return MemoryEntry(
            memory_id=f"mem_{uuid4().hex[:12]}",
            scope=entry_scope,
            repo_key=None if entry_scope == "global" else trajectory.repo_key,
            task_type=resolved_type,
            title=title,
            key_facts=key_facts,
            script=script,
            trajectory_exemplar=exemplar[:5],
            anti_patterns=[],
            source_model=self.llm.model_id,
        )

    def _distill_deterministic(
        self,
        trajectory: TurnTrajectory,
        compacted: list[ToolStepSummary],
        *,
        entry_scope: EntryScope,
        task_type: TaskType,
    ) -> MemoryEntry:
        exemplar = _deterministic_exemplar(compacted, entry_scope)
        tools_seq = " -> ".join(step.tool for step in exemplar) or "explore_behavior -> read_lines"
        factors = extract_heuristic_factors(
            trajectory.question,
            task_type,
            exclude_repo_key=trajectory.repo_key if entry_scope == "global" else None,
        )
        if tools_seq not in factors:
            factors.append(tools_seq)
        script = [
            f"For '{TASK_FACT_LABELS[task_type]}' tasks, investigate progressively via {tools_seq}."
        ]
        for step in exemplar:
            script.append(f"Call {step.tool}: {step.goal}.")
        if task_type == "unanswerable":
            script.append("After confirming zero matching definitions or literals across scoped searches, return insufficient_evidence and document checked scope.")
        else:
            script.append("Verify key branches and error paths in source then stop concisely, citing only evidence IDs read in this turn.")
        return MemoryEntry(
            memory_id=f"mem_{uuid4().hex[:12]}",
            scope=entry_scope,
            repo_key=None if entry_scope == "global" else trajectory.repo_key,
            task_type=task_type,
            title=f"{TASK_FACT_LABELS[task_type]} ({tools_seq})",
            key_facts=factors[:6],
            script=script[:6],
            trajectory_exemplar=exemplar[:5],
            anti_patterns=[],
            source_model=trajectory.model_id or "deterministic",
        )

    def upsert(
        self,
        candidate: MemoryEntry,
        *,
        config: MemoryConfig,
        turn_id: str | None = None,
        dry_run: bool = False,
    ) -> dict:
        candidate = desensitize_entry(candidate)
        existing_entries = self.store.list_entries(
            scope=candidate.scope,
            repo_key=candidate.repo_key,
            status="active",
        )
        duplicate, sim = self._find_duplicate(candidate, existing_entries)
        if duplicate is not None and sim >= config.dedup_threshold:
            merged = _merge_entries(duplicate, candidate, config.max_anti_patterns)
            merged = desensitize_entry(merged)
            if not dry_run:
                vecs, eid = self._embed_facts(merged.key_facts)
                self.store.save_entry(merged, fact_vectors=vecs, embedder_id=eid)
                self.store.record_revision(
                    memory_id=merged.memory_id,
                    version=merged.version,
                    action="merge",
                    turn_id=turn_id,
                    reason=f"semantic_dedup_merge(sim={sim:.3f})",
                    before=duplicate.model_dump(mode="json"),
                    after=merged.model_dump(mode="json"),
                )
            return {
                "action": "merge",
                "memory_id": merged.memory_id,
                "scope": merged.scope,
                "version": merged.version,
                "similarity": round(sim, 4),
                "dry_run": dry_run,
                "entry": merged.model_dump(mode="json") if dry_run else None,
            }

        if not dry_run:
            vecs, eid = self._embed_facts(candidate.key_facts)
            self.store.save_entry(candidate, fact_vectors=vecs, embedder_id=eid)
            self.store.record_revision(
                memory_id=candidate.memory_id,
                version=candidate.version,
                action="add",
                turn_id=turn_id,
                reason="build_proceduralization",
                before=None,
                after=candidate.model_dump(mode="json"),
            )
        return {
            "action": "add",
            "memory_id": candidate.memory_id,
            "scope": candidate.scope,
            "version": candidate.version,
            "similarity": round(sim, 4),
            "dry_run": dry_run,
            "entry": candidate.model_dump(mode="json") if dry_run else None,
        }

    def build_and_upsert(
        self,
        trajectory: TurnTrajectory,
        *,
        config: MemoryConfig,
        task_type_override: TaskType | None = None,
        target_scopes_override: list[EntryScope] | None = None,
        dry_run: bool = False,
    ) -> list[dict]:
        outcomes = []
        scopes = (
            list(target_scopes_override)
            if target_scopes_override is not None
            else resolve_target_scopes(trajectory, config.scope)
        )
        for entry_scope in scopes:
            entry = self.distill(
                trajectory,
                entry_scope=entry_scope,
                task_type_override=task_type_override,
            )
            outcomes.append(
                self.upsert(
                    entry,
                    config=config,
                    turn_id=trajectory.turn_id,
                    dry_run=dry_run,
                )
            )
        return outcomes

    def _embed_facts(self, facts: list[str]) -> tuple[list[bytes] | None, str | None]:
        if self.embedder is None or not facts:
            return None, None
        try:
            embedder_id = getattr(self.embedder, "identity", type(self.embedder).__name__)
            return self.embedder.embed(facts, query=False), embedder_id
        except Exception:
            return None, None

    def _find_duplicate(
        self, candidate: MemoryEntry, existing: list[MemoryEntry]
    ) -> tuple[MemoryEntry | None, float]:
        if not existing:
            return None, 0.0
        if self.embedder is not None:
            try:
                cand_vecs = self.embedder.embed(candidate.key_facts, query=True)
                existing_vecs = self.retriever.ensure_entry_vectors(existing)
                best_entry, best_sim = None, 0.0
                for entry in existing:
                    vecs = existing_vecs.get(entry.memory_id)
                    if not vecs:
                        continue
                    sim = avefact_similarity(cand_vecs, vecs)
                    if sim > best_sim:
                        best_entry, best_sim = entry, sim
                if best_entry is not None:
                    return best_entry, best_sim
            except Exception:
                pass
        # Lexical fallback for dedup when no vector model is available.
        cand_set = {f.lower() for f in candidate.key_facts}
        cand_tools = [s.tool for s in candidate.trajectory_exemplar]
        best_entry, best_sim = None, 0.0
        for entry in existing:
            e_set = {f.lower() for f in entry.key_facts}
            union = cand_set | e_set
            jaccard = len(cand_set & e_set) / len(union) if union else 0.0
            e_tools = [s.tool for s in entry.trajectory_exemplar]
            tool_match = 1.0 if cand_tools and cand_tools == e_tools else 0.0
            sim = 0.65 * jaccard + 0.35 * tool_match
            if entry.task_type == candidate.task_type:
                sim = min(1.0, sim + 0.05)
            if sim > best_sim:
                best_entry, best_sim = entry, sim
        return best_entry, best_sim


def _deterministic_exemplar(
    compacted: list[ToolStepSummary], scope: EntryScope
) -> list[TrajectoryStep]:
    steps = []
    for idx, step in enumerate(compacted[:5], start=1):
        steps.append(
            TrajectoryStep(
                step=idx,
                tool=step.name,
                args_template=desensitize_arguments(
                    step.name, step.arguments, scope=scope
                ),
                goal=TOOL_GOAL_DEFAULTS.get(step.name, "执行代码调查步骤"),
            )
        )
    return steps


def _merge_entries(
    existing: MemoryEntry, incoming: MemoryEntry, max_anti_patterns: int
) -> MemoryEntry:
    merged_facts = list(dict.fromkeys([*existing.key_facts, *incoming.key_facts]))[:8]
    merged_script = list(dict.fromkeys([*existing.script, *incoming.script]))[:6]
    merged_anti = list(dict.fromkeys([*existing.anti_patterns, *incoming.anti_patterns]))[
        :max_anti_patterns
    ]
    exemplar = existing.trajectory_exemplar or incoming.trajectory_exemplar
    return existing.model_copy(
        update={
            "key_facts": merged_facts,
            "script": merged_script,
            "trajectory_exemplar": exemplar,
            "anti_patterns": merged_anti,
            "source_model": incoming.source_model or existing.source_model,
            "version": existing.version + 1,
            "updated_at": utc_now(),
        }
    )
