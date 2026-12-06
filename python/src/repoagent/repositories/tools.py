"""GitHub repository pool directory browsing helper."""

from repoagent.execution.contracts import origin_fields
from repoagent.tools.store import (
    ToolParameterError,
    integer,
    page_items,
    safe_relative,
)


class CursorStale(ToolParameterError):
    pass


class RepositoryTools:
    """Read-only directory listing for pinned GitHub revisions in the Web pool."""

    def __init__(self, source):
        self.source = source

    def _base(self):
        d = self.source.descriptor()
        return origin_fields(d) | {
            "commit": d.commit,
            "state": d.state,
            "coverage": d.coverage,
            "index_generation": d.index_generation,
            "limitations": [],
        }

    def list_directory(self, path="", limit=20, cursor=0):
        safe_relative(path, allow_root=True)
        prefix, rows = path + "/" if path else "", {}
        for entry in self.source.store.entries(self.source.version):
            if not entry["path"].startswith(prefix):
                continue
            rest = entry["path"][len(prefix) :]
            name, separator, _ = rest.partition("/")
            if not name:
                continue
            rows[name] = {
                "name": name,
                "type": "directory" if separator or entry["type"] == "tree" else "file",
            }
            if not separator and entry["type"] != "tree":
                rows[name].update(
                    policy=entry["policy"],
                    status=entry["parse_state"],
                    fetch_state=entry["fetch_state"],
                    fetch_error=entry["fetch_error"],
                )
        if path and not rows:
            raise ToolParameterError("Directory not in fixed catalog")
        integer(cursor, 0, 2**31 - 1)
        return page_items(
            self._base() | {"path": path},
            [rows[k] for k in sorted(rows)],
            limit,
            cursor,
        )
