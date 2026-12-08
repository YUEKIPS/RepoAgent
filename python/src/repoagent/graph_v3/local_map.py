"""Query-scoped static architecture coordinates derived from the graph-facts index.

Builds a compact, zero-LLM local map strictly anchored to files/classes already hit by
`explore_behavior`:
  - `file_classes`: unread top-level sibling classes in hit multi-class production files
    (bridging large-file gaps beyond `omitted_symbols`'s +/-160-line window).
  - `coupled_families`: 1-hop coupled production `INHERITS` families reached from hit
    classes or imports/calls in hit files (excluding test/mock subclasses).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

CLASS_KINDS = ("class", "interface", "struct", "trait")
NON_PROD_DIRS = frozenset(
    {
        "test",
        "tests",
        "__tests__",
        "testing",
        "spec",
        "specs",
        "fixtures",
        "testdata",
        "doc",
        "docs",
        "example",
        "examples",
        "sample",
        "samples",
        "bench",
        "benchmark",
        "benchmarks",
        "perf",
        "vendor",
        "third_party",
        "node_modules",
        "dist",
        "build",
    }
)
NON_PROD_FILE_RE = re.compile(
    r"(?:^test_.*|_test\.[^.]+|\.test\.[^.]+|\.spec\.[^.]+|"
    r"_pb2(?:_grpc)?\.py|\.pb\.go|\.generated\.[^.]+|\.min\.js)$",
    re.IGNORECASE,
)
ERROR_NAME_RE = re.compile(r"(?:Error|Exception|Warning|Timeout)$")
ERROR_QUERY_RE = re.compile(
    r"\b(?:error|errors|exception|exceptions|raise|raises|raised|timeout|fail|fails|failure|warning)\b|"
    r"异常|报错|错误|超时|抛出",
    re.IGNORECASE,
)
MAX_ENUMERATED_SUBCLASSES = 30


def is_production_path(path: str | None) -> bool:
    """Return True when a repository path looks like production source (non-test/doc/vendor)."""
    if not path:
        return False
    parts = [part.lower() for part in path.replace("\\", "/").split("/") if part]
    if not parts:
        return False
    if any(part in NON_PROD_DIRS for part in parts[:-1]):
        return False
    return not bool(NON_PROD_FILE_RE.search(parts[-1]))


def _module_label(path: str, name: str, *, include_parent: bool = False) -> str:
    """Disambiguate colliding subclass names like `qpu.Client` or `terraform.runner.Runner`."""
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if not parts:
        return name
    stem = parts[-1].rsplit(".", 1)[0]
    if stem in {"__init__", "index", "mod"} and len(parts) >= 2:
        return f"{parts[-2]}.{name}"
    if include_parent and len(parts) >= 2:
        return f"{parts[-2]}.{stem}.{name}"
    return f"{stem}.{name}" if stem else name


def _overlap_lines(sl: int, el: int, intervals: list[tuple[int, int]]) -> int:
    total = 0
    for cs, ce in intervals:
        lo, hi = max(sl, cs), min(el, ce)
        if lo <= hi:
            total += hi - lo + 1
    return total


def build_local_map(
    inv,
    shown_by_path: dict[str, list[tuple[int, int]]],
    hit_node_ids: list[str] | set[str],
    *,
    question: str = "",
    relations: list[dict] = (),
    max_files: int = 3,
    max_classes_per_file: int = 10,
    max_families: int = 3,
    max_subclasses: int = 6,
) -> dict:
    """Build compact query-scoped `file_classes` and `coupled_families` from hit graph nodes."""
    if inv.graph is None or not shown_by_path:
        return {}

    kind_slots = ",".join("?" for _ in CLASS_KINDS)

    # 1. `file_classes`: unread top-level sibling classes in hit multi-class production files.
    file_classes: dict[str, list[str]] = {}
    shown_prod_paths = [p for p in shown_by_path if is_production_path(p)]
    for wpath in shown_prod_paths:
        if len(file_classes) >= max_files:
            break
        merged = inv._merge_line_intervals(shown_by_path[wpath])
        file_ids = {
            row[0]
            for row in inv.graph.execute(
                "SELECT id FROM node WHERE path=? AND kind='file'", (wpath,)
            )
        }
        rows = list(
            inv.graph.execute(
                f"""SELECT id, name, line, end_line, parent FROM node
                WHERE path=? AND kind IN ({kind_slots})
                  AND line IS NOT NULL AND end_line IS NOT NULL
                ORDER BY line, col, id""",
                (wpath, *CLASS_KINDS),
            )
        )
        top_level = [
            row for row in rows if row["parent"] is None or row["parent"] in file_ids
        ]
        if len(top_level) < 2:
            continue
        unread: list[str] = []
        for row in top_level:
            sl, el = int(row["line"]), int(row["end_line"])
            span = max(1, el - sl + 1)
            cov = _overlap_lines(sl, el, merged)
            if cov >= min(15, max(1, (span + 1) // 2)):
                continue
            unread.append(f"{row['name']}:{sl}-{el}")
        if not unread:
            continue
        if len(unread) > max_classes_per_file:
            extra = len(unread) - max_classes_per_file
            unread = unread[:max_classes_per_file] + [f"+{extra} more"]
        file_classes[wpath] = unread

    # 2. `coupled_families`: production INHERITS families directly hit or 1-hop coupled.
    direct_class_ids: set[str] = set()
    seed_ids = set(hit_node_ids or ())
    for edge in relations:
        if edge.get("source"):
            seed_ids.add(edge["source"])
        if edge.get("target"):
            seed_ids.add(edge["target"])

    # Also include classes whose definition overlaps a shown window in hit production files.
    for wpath in shown_prod_paths[:6]:
        merged = inv._merge_line_intervals(shown_by_path[wpath])
        for row in inv.graph.execute(
            f"""SELECT id, line, end_line FROM node
            WHERE path=? AND kind IN ({kind_slots})
              AND line IS NOT NULL AND end_line IS NOT NULL""",
            (wpath, *CLASS_KINDS),
        ):
            if _overlap_lines(int(row["line"]), int(row["end_line"]), merged) > 0:
                direct_class_ids.add(row["id"])

    if seed_ids:
        seed_list = sorted(seed_ids)[:128]
        slots = ",".join("?" for _ in seed_list)
        parent_candidates: set[str] = set()
        for row in inv.graph.execute(
            f"SELECT id, path, kind, parent FROM node WHERE id IN ({slots})",
            seed_list,
        ):
            if not is_production_path(row["path"]):
                continue
            if row["kind"] in CLASS_KINDS:
                direct_class_ids.add(row["id"])
            elif row["parent"]:
                parent_candidates.add(row["parent"])
        if parent_candidates:
            pslots = ",".join("?" for _ in parent_candidates)
            for row in inv.graph.execute(
                f"SELECT id, path FROM node WHERE id IN ({pslots}) AND kind IN ({kind_slots})",
                (*sorted(parent_candidates), *CLASS_KINDS),
            ):
                if is_production_path(row["path"]):
                    direct_class_ids.add(row["id"])

    coupled_class_ids: set[str] = set(direct_class_ids)
    # 1-hop CALLS/IMPORTS from shown production files to production classes.
    if shown_prod_paths:
        fpaths = shown_prod_paths[:6]
        fslots = ",".join("?" for _ in fpaths)
        for row in inv.graph.execute(
            f"""SELECT DISTINCT n.id, n.path FROM edge e
            JOIN node n ON n.id = e.dst
            WHERE e.path IN ({fslots})
              AND e.kind IN ('CALLS', 'IMPORTS', 'INHERITS')
              AND n.kind IN ({kind_slots})""",
            (*fpaths, *CLASS_KINDS),
        ):
            if is_production_path(row["path"]):
                coupled_class_ids.add(row["id"])

    # Walk 1-hop INHERITS up from any hit/coupled subclass to discover its base & siblings.
    base_candidates: set[str] = set(coupled_class_ids)
    if coupled_class_ids:
        c_list = sorted(coupled_class_ids)[:160]
        cslots = ",".join("?" for _ in c_list)
        for row in inv.graph.execute(
            f"""SELECT DISTINCT n.id, n.path FROM edge e
            JOIN node n ON n.id = e.dst
            WHERE e.src IN ({cslots}) AND e.kind = 'INHERITS'
              AND n.kind IN ({kind_slots})""",
            (*c_list, *CLASS_KINDS),
        ):
            if is_production_path(row["path"]):
                base_candidates.add(row["id"])

    coupled_families: list[str] = []
    if base_candidates:
        b_list = sorted(base_candidates)[:160]
        bslots = ",".join("?" for _ in b_list)
        base_rows = {
            row["id"]: row
            for row in inv.graph.execute(
                f"SELECT id, path, name, line FROM node WHERE id IN ({bslots}) AND kind IN ({kind_slots})",
                (*b_list, *CLASS_KINDS),
            )
            if is_production_path(row["path"])
        }
        kids_by_base: dict[str, list] = defaultdict(list)
        seen_kid_key: set[tuple[str, str, str]] = set()
        if base_rows:
            r_list = sorted(base_rows)
            rslots = ",".join("?" for _ in r_list)
            for row in inv.graph.execute(
                f"""SELECT e.dst AS base_id, n.id, n.path, n.name, n.line
                FROM edge e JOIN node n ON n.id = e.src
                WHERE e.dst IN ({rslots}) AND e.kind = 'INHERITS'
                  AND n.kind IN ({kind_slots})
                ORDER BY n.name, n.path, n.line""",
                (*r_list, *CLASS_KINDS),
            ):
                if not is_production_path(row["path"]):
                    continue
                dedup = (row["base_id"], row["path"], row["name"])
                if dedup in seen_kid_key:
                    continue
                seen_kid_key.add(dedup)
                kids_by_base[row["base_id"]].append(row)

        allow_error_families = bool(question and ERROR_QUERY_RE.search(question))
        ranked_bases = []
        for base_id, kids in kids_by_base.items():
            if len(kids) < 2:
                continue
            base = base_rows[base_id]
            is_err = bool(ERROR_NAME_RE.search(base["name"]))
            if is_err and not allow_error_families:
                continue
            is_direct = base_id in direct_class_ids or any(
                k["id"] in direct_class_ids for k in kids
            )
            in_shown_file = base["path"] in shown_by_path
            ranked_bases.append(
                (
                    is_err,
                    not is_direct,
                    not in_shown_file,
                    -min(len(kids), 12),
                    base["path"],
                    base["line"] or 0,
                    base_id,
                )
            )
        ranked_bases.sort()
        for item in ranked_bases[:max_families]:
            base_id = item[-1]
            base = base_rows[base_id]
            kids = kids_by_base[base_id]
            if len(kids) > MAX_ENUMERATED_SUBCLASSES:
                coupled_families.append(
                    f"{base['name']} ({base['path']}:{base['line']}) <- [{len(kids)} subclasses]"
                )
                continue
            name_counts = Counter(k["name"] for k in kids)
            first_pass = [
                _module_label(k["path"], k["name"])
                if (k["name"] == base["name"] or name_counts[k["name"]] > 1)
                else k["name"]
                for k in kids
            ]
            label_counts = Counter(first_pass)
            labels = [
                _module_label(k["path"], k["name"], include_parent=True)
                if label_counts[lbl] > 1
                else lbl
                for k, lbl in zip(kids, first_pass)
            ]
            labels = sorted(dict.fromkeys(labels))
            shown = ", ".join(labels[:max_subclasses])
            extra = f", +{len(labels) - max_subclasses} more" if len(labels) > max_subclasses else ""
            coupled_families.append(
                f"{base['name']} ({base['path']}:{base['line']}) <- [{shown}{extra}]"
            )

    result: dict = {}
    if file_classes:
        result["file_classes"] = file_classes
    if coupled_families:
        result["coupled_families"] = coupled_families
    return result
