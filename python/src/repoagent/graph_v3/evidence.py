"""Project only returned source bytes into immutable investigation evidence."""

import json
from dataclasses import asdict, dataclass

from repoagent.execution.contracts import Evidence

from .index import json_text
from .source import digest
from .syntax import line_map


@dataclass(frozen=True)
class SourceFragment:
    path: str
    blob_id: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    text: str
    truncated: bool


def source_fragment(path, blob, raw, start, end, locate):
    return SourceFragment(
        path,
        blob,
        locate(start),
        locate(end - 1),
        start,
        end,
        raw[start:end].decode(),
        (start > 0 and raw[start - 1] != 10)
        or (end < len(raw) and raw[end - 1] != 10 and raw[end] != 10),
    )


def window_ranges(raw, window):
    offsets = [0, *(index + 1 for index, byte in enumerate(raw) if byte == 10)]
    first = last = previous = None
    for row in window["lines"]:
        line = row["line"]
        if not 1 <= line <= len(offsets):
            raise ValueError("evidence_source_mismatch")
        start = offsets[line - 1]
        stop = offsets[line] - 1 if line < len(offsets) else len(raw)
        encoded = row["text"].encode()
        end = start + len(encoded)
        if end > stop or raw[start:end] != encoded or row["truncated"] != (end < stop):
            raise ValueError("evidence_source_mismatch")
        if first is not None and line != previous + 1:
            if last > first:
                yield first, last
            first = None
        if first is None:
            first = start
        last, previous = end, line
        if row["truncated"]:
            if last > first:
                yield first, last
            first = None
    if first is not None and last > first:
        yield first, last


def project_source(investigation, name, result):
    """Keep paging and navigation metadata in the observation, source text in evidence."""
    if name not in {"read_lines", "explore_behavior", "find_definitions"}:
        return result, []
    if name == "find_definitions" and not any(
        isinstance(item, dict) and isinstance(item.get("source"), dict)
        for item in (result.get("items") or [])
    ):
        return result, []
    identity = investigation.describe()
    if any(result.get(key) != value for key, value in identity.items()):
        raise ValueError("evidence_source_mismatch")
    groups = []
    projected = result.copy()

    def _verify_span_fragment(path, span):
        file = investigation.file_record(path)
        if (
            file is None
            or file["state"] != "readable"
            or file["blob"] != span["blob_id"]
        ):
            raise ValueError("evidence_source_mismatch")
        raw = file["utf8"]
        start, end = span["start_byte"], span["end_byte"]
        if (
            not 0 <= start < end <= len(raw)
            or raw[start:end] != span["text"].encode()
        ):
            raise ValueError("evidence_source_mismatch")
        fragment = source_fragment(
            path, file["blob"], raw, start, end, line_map(raw)
        )
        if (fragment.start_line, fragment.end_line) != (
            span["start_line"],
            span["end_line"],
        ):
            raise ValueError("evidence_source_mismatch")
        return fragment

    if name == "read_lines":
        projected["items"] = []
        for item in result["items"]:
            view = {k: v for k, v in item.items() if k != "text"}
            projected["items"].append(view)
            if item.get("status") != "matched" or not item.get("text"):
                continue
            groups.append((view, [_verify_span_fragment(item["path"], item)]))
    elif name == "find_definitions":
        projected["items"] = []
        for item in result["items"]:
            src = item.get("source")
            if not isinstance(src, dict):
                projected["items"].append(item)
                continue
            source_view = {k: v for k, v in src.items() if k != "text"}
            item_view = {**item, "source": source_view}
            projected["items"].append(item_view)
            if src.get("status") != "matched" or not src.get("text"):
                continue
            groups.append(
                (source_view, [_verify_span_fragment(item["path"], src)])
            )
    else:
        projected["windows"] = []
        for window in result["windows"]:
            file = investigation.file_record(window["path"])
            if file is None or file["state"] != "readable":
                raise ValueError("evidence_source_mismatch")
            raw = file["utf8"]
            locate = line_map(raw)
            view = {
                **window,
                "lines": [
                    {"line": row["line"], "truncated": row["truncated"]}
                    for row in window["lines"]
                ],
            }
            projected["windows"].append(view)
            groups.append((view, [
                source_fragment(window["path"], file["blob"], raw, start, end, locate)
                for start, end in window_ranges(raw, window)
            ]))
    return projected, groups


class EvidenceLog:
    def __init__(self, session):
        self.session = session
        self.db = session.db
        self.identity = session.investigation.describe()

    def register(self, fragments):
        evidence = {}
        with self.db:
            for fragment in dict.fromkeys(fragments):
                data = json_text(asdict(fragment))
                key = digest(self.identity["snapshot_id"], data)
                self.db.execute(
                    "INSERT OR IGNORE INTO qa_evidence(session, fragment_key, fragment) VALUES(?,?,?)",
                    (self.session.id, key, data),
                )
                row = self.db.execute(
                    "SELECT seq,fragment FROM qa_evidence WHERE session=? AND fragment_key=?",
                    (self.session.id, key),
                ).fetchone()
                if row["fragment"] != data:
                    raise ValueError("evidence_identity_conflict")
                identifier = f"E{row['seq']}"
                evidence[fragment] = Evidence(
                    evidence_id=identifier,
                    source_kind="local_snapshot",
                    snapshot_id=self.identity["snapshot_id"],
                    repo_id="source",
                    commit=self.identity["commit"],
                    path=fragment.path,
                    start_line=fragment.start_line,
                    end_line=fragment.end_line,
                    text=fragment.text,
                )
        return evidence

    def preview(self, identifier):
        if (
            not identifier.startswith("E")
            or not identifier[1:].isascii()
            or not identifier[1:].isdigit()
        ):
            raise ValueError("unknown_evidence_id")
        row = self.db.execute(
            "SELECT fragment FROM qa_evidence WHERE session=? AND seq=?",
            (self.session.id, int(identifier[1:])),
        ).fetchone()
        if row is None:
            raise ValueError("unknown_evidence_id")
        return json.loads(row["fragment"])
