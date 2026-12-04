"""Training-time deterministic EvidenceBench feedback for verifiable MemP updates.

Computes anonymized, path-free coverage, precision, and discovery-speed diagnostics
against a training-only Reference Evidence Set. NEVER exposes file paths, symbol names,
or reference answer text into procedural memory prompts or stored entries.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import TurnTrajectory

Interval = tuple[int, int]


def _merge_intervals(intervals: list[Interval]) -> list[Interval]:
    valid = sorted((min(s, e), max(s, e)) for s, e in intervals if s > 0 and e > 0)
    if not valid:
        return []
    merged: list[Interval] = [valid[0]]
    for start, end in valid[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _interval_length(intervals: list[Interval]) -> int:
    return sum(end - start + 1 for start, end in _merge_intervals(intervals))


def _interval_overlap(left: list[Interval], right: list[Interval]) -> int:
    a = _merge_intervals(left)
    b = _merge_intervals(right)
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo <= hi:
            total += hi - lo + 1
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _norm_path(raw: str | None) -> str:
    return (raw or "").replace("\\", "/").strip().lstrip("/")


def load_reference_evidence(path: Path) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Load training-only Reference Evidence JSON keyed by task_id and question text."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    tasks = raw.get("tasks") or {}
    by_id: dict[str, list[dict]] = {}
    by_question: dict[str, list[dict]] = {}
    for tid, item in tasks.items():
        if not isinstance(item, dict):
            continue
        spans = [sp for sp in (item.get("spans") or []) if isinstance(sp, dict)]
        if not spans:
            continue
        by_id[str(tid)] = spans
        q = str(item.get("question") or "").strip()
        if q:
            by_question[q] = spans
    return by_id, by_question


def evaluate_trajectory_evidence(
    trajectory: TurnTrajectory,
    reference_spans: list[dict[str, Any]],
    *,
    context_margin: int = 10,
) -> dict[str, Any] | None:
    """Compute anonymized EvidenceBench scalar metrics & diagnosis tags for a TurnTrajectory."""
    if not reference_spans:
        return None

    read_raw: dict[str, list[Interval]] = {}
    step_reads: list[dict[str, list[Interval]]] = []
    seen_sigs: set[tuple[str, str]] = set()
    wasted = 0

    for step in trajectory.steps:
        sig = (step.name, json.dumps(step.arguments or {}, sort_keys=True, ensure_ascii=False))
        is_dup = sig in seen_sigs
        seen_sigs.add(sig)
        is_empty = (not step.ok) or (step.hit_count is not None and step.hit_count <= 0)
        if is_dup or is_empty:
            wasted += 1

        per_step: dict[str, list[Interval]] = {}
        for sp in step.read_spans or []:
            p = _norm_path(sp.get("path"))
            sl, el = sp.get("start_line"), sp.get("end_line")
            if p and sl is not None and el is not None:
                iv = (min(int(sl), int(el)), max(int(sl), int(el)))
                per_step.setdefault(p, []).append(iv)
                read_raw.setdefault(p, []).append(iv)
        step_reads.append({k: _merge_intervals(v) for k, v in per_step.items()})

    # Fall back to cited_snippets if read_spans wasn't populated (e.g. legacy synthetic tests)
    cited_raw: dict[str, list[Interval]] = {}
    for snip in trajectory.cited_snippets or []:
        if not isinstance(snip, dict):
            continue
        p = _norm_path(snip.get("path"))
        sl, el = snip.get("start_line"), snip.get("end_line")
        if p and sl is not None and el is not None:
            iv = (min(int(sl), int(el)), max(int(sl), int(el)))
            cited_raw.setdefault(p, []).append(iv)
            if not read_raw:
                read_raw.setdefault(p, []).append(iv)

    read_by_file = {k: _merge_intervals(v) for k, v in read_raw.items()}
    cited_by_file = {k: _merge_intervals(v) for k, v in cited_raw.items()}

    total_w = 0.0
    read_cov_w = 0.0
    cite_cov_w = 0.0
    primaries: list[tuple[str, int, int]] = []
    primary_hits = 0
    ref_padded: dict[str, list[Interval]] = {}
    ref_files: set[str] = set()

    for sp in reference_spans:
        p = _norm_path(sp.get("path"))
        sl, el = int(sp["start_line"]), int(sp["end_line"])
        tier = str(sp.get("tier") or "primary")
        w = float(sp.get("weight", 1.0 if tier == "primary" else 0.35))
        total_w += w
        ref_files.add(p)
        span_len = max(1, el - sl + 1)
        span_iv = [(sl, el)]
        ref_padded.setdefault(p, []).append((max(1, sl - context_margin), el + context_margin))

        r_ov = _interval_overlap(span_iv, read_by_file.get(p, []))
        c_ov = _interval_overlap(span_iv, cited_by_file.get(p, []))
        read_cov_w += w * min(1.0, r_ov / span_len)
        cite_cov_w += w * min(1.0, c_ov / span_len)
        if tier == "primary":
            primaries.append((p, sl, el))
            if r_ov > 0:
                primary_hits += 1

    r_read = read_cov_w / total_w if total_w > 0 else 0.0
    r_cite = cite_cov_w / total_w if total_w > 0 else 0.0
    primary_hit_rate = primary_hits / len(primaries) if primaries else r_read

    total_read_lines = sum(_interval_length(ivs) for ivs in read_by_file.values())
    matched_read_lines = sum(
        _interval_overlap(ivs, ref_padded.get(p, []))
        for p, ivs in read_by_file.items()
    )
    p_read = matched_read_lines / total_read_lines if total_read_lines > 0 else 0.0
    read_files = set(read_by_file.keys())
    p_file = len(read_files & ref_files) / len(read_files) if read_files else 0.0

    ttfh: int | None = None
    targets = primaries or [
        (_norm_path(sp.get("path")), int(sp["start_line"]), int(sp["end_line"]))
        for sp in reference_spans
    ]
    for step_idx, s_spans in enumerate(step_reads, start=1):
        if any(_interval_overlap([(sl, el)], s_spans.get(p, [])) > 0 for p, sl, el in targets):
            ttfh = step_idx
            break

    total_calls = len(trajectory.steps) or trajectory.tool_calls
    wcr = wasted / total_calls if total_calls > 0 else 1.0

    ttfh_score = max(0.0, 1.0 - (ttfh - 1) / 10.0) if ttfh is not None else 0.0
    trace_score = round(
        100.0
        * (
            0.45 * (0.65 * r_read + 0.35 * r_cite)
            + 0.25 * (0.50 * p_read + 0.50 * p_file)
            + 0.30 * (0.50 * ttfh_score + 0.50 * (1.0 - wcr))
        ),
        2,
    )

    diagnosis: list[str] = []
    if primary_hit_rate < 0.65 or r_read < 0.50:
        diagnosis.append("missed_core_evidence")
    if p_read < 0.18 and p_file < 0.35 and trace_score < 70.0:
        diagnosis.append("low_evidence_precision")
    if ttfh is None or ttfh > 7:
        diagnosis.append("slow_core_discovery")
    if wcr > 0.25:
        diagnosis.append("high_wasted_calls")

    return {
        "weighted_recall_read": round(r_read, 4),
        "weighted_recall_cite": round(r_cite, 4),
        "primary_hit_rate": round(primary_hit_rate, 4),
        "evidence_precision_read": round(p_read, 4),
        "file_precision": round(p_file, 4),
        "ttfh": ttfh,
        "wasted_call_rate": round(wcr, 4),
        "trace_score": trace_score,
        "diagnosis": diagnosis,
    }
