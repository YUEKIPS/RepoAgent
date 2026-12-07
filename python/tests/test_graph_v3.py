"""Offline acceptance for the fixed-source graph investigation candidate."""

from contextlib import closing
from struct import pack

import pytest

from repoagent.graph_v3.bindings import Project
from repoagent.graph_v3.explore import MAX_BYTES
from repoagent.graph_v3.index import build, json_text, metadata
from repoagent.graph_v3.session import InvestigationSession
from repoagent.graph_v3.source import git, open_readonly, prepare
from repoagent.graph_v3.syntax import extract, split_ranges
from repoagent.graph_v3.tools import Investigation
from repoagent.graph_v3.vector import build_vectors
from repoagent.snapshots.languages import language_for

PYTHON = {
    "checkout.py": "from auth import validate as check\n\ndef entry():\n    submit()\n\n"
    "def submit():\n    check()\n    check()\n",
    "auth.py": "def validate():\n    raise ValueError('库存不足')\n",
}

LANGUAGES = {
    "python": (PYTHON, "checkout.py", "auth.py"),
    "java": (
        {
            "Checkout.java": "package shop; class Checkout { void submit() { Auth.validate(); } }",
            "Auth.java": "package shop; class Auth { static void validate() {} }",
        },
        "Checkout.java",
        "Auth.java",
    ),
    "javascript": (
        {
            "checkout.js": "import { validate as check } from './auth.js'; export function submit() { check(); }",
            "auth.js": "export function validate() {}",
        },
        "checkout.js",
        "auth.js",
    ),
    "typescript": (
        {
            "checkout.ts": "import { validate as check } from './auth'; export function submit(): void { check(); }",
            "auth.ts": "export function validate(): void {}",
        },
        "checkout.ts",
        "auth.ts",
    ),
    "tsx": (
        {
            "checkout.tsx": "import { validate as check } from './auth'; export function submit(): void { check(); }",
            "auth.tsx": "export function validate(): void {}",
        },
        "checkout.tsx",
        "auth.tsx",
    ),
    "go": (
        {
            "checkout.go": 'package main\nimport checks "example.org/shop/auth"\nfunc submit(){ checks.Validate() }',
            "auth/check.go": "package auth\nfunc Validate() {}",
        },
        "checkout.go",
        "auth/check.go",
    ),
    "csharp": (
        {
            "Checkout.cs": "using Check = Shop.Auth; namespace Client; class Checkout { void Submit() { Check.Validate(); } }",
            "Auth.cs": "namespace Shop; public class Auth { public static void Validate() {} }",
        },
        "Checkout.cs",
        "Auth.cs",
    ),
    "c": (
        {
            "checkout.c": '#include "auth.h"\nvoid submit(void){ validate(); }\n',
            "auth.h": "void validate(void);\n",
            "auth.c": '#include "auth.h"\nvoid validate(void) {}\n',
        },
        "checkout.c",
        "auth.c",
    ),
    "cpp": (
        {
            "checkout.cpp": '#include "auth.hpp"\nvoid submit(){ shop::validate(); }\n',
            "auth.hpp": "namespace shop { void validate(); }\n",
            "auth.cpp": '#include "auth.hpp"\nnamespace shop { void validate() {} }\n',
        },
        "checkout.cpp",
        "auth.cpp",
    ),
    "rust": (
        {
            "src/main.rs": "mod auth;\nuse crate::auth::validate as check;\nfn submit() { check(); }",
            "src/auth.rs": "pub fn validate() {}",
        },
        "src/main.rs",
        "src/auth.rs",
    ),
    "php": (
        {
            "checkout.php": "<?php namespace Client; use function Shop\\validate as check; function submit() { check(); }",
            "auth.php": "<?php namespace Shop; function validate() {}",
        },
        "checkout.php",
        "auth.php",
    ),
}


def commit(repo, files):
    for path, content in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode() if isinstance(content, str) else content)
    git(repo, "add", "-A")
    git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "-qm",
        "fixture",
    )
    return git(repo, "rev-parse", "HEAD").decode().strip()


@pytest.mark.parametrize("language", LANGUAGES)
def test_language_capture_and_binding(language, tmp_path):
    files, caller, callee = LANGUAGES[language]
    facts = {
        path: extract(path, content.encode(), language_for(path))
        for path, content in files.items()
    }
    counts = {
        path: (len(content.encode()), content.count("\n") + 1)
        for path, content in files.items()
    }
    project = Project(
        "fixture", facts, counts, {"": "example.org/shop"} if language == "go" else {}
    )
    assert all(item.parses == 1 and item.state == "parsed" for item in facts.values())
    bound = [
        project.resolve(caller, ref)
        for ref in facts[caller].references
        if ref.kind == "CALLS"
    ]
    assert any(
        len(hit.targets) == 1 and hit.targets[0].path == callee for hit in bound
    ), (facts, bound)
    assert all(
        position.span.end <= counts[path][0]
        for path, item in facts.items()
        for position in item.definitions + item.references
    )
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    git(repo, "init", "--quiet")
    if language == "go":
        files = files | {"go.mod": "module example.org/shop\n"}
    snapshot = prepare(data, repo, commit(repo, files))
    build(data, snapshot)
    with closing(Investigation(data, snapshot)) as inv:
        definition = inv.find_definitions(path=caller)["items"]
        submit = next(node for node in definition if node["name"].lower() == "submit")
        query = inv.query_relations(submit["symbol_id"], kinds=["CALLS"])
        targets = {
            node["symbol_id"] for node in query["definitions"] if node["path"] == callee
        }
        assert any(edge["target"] in targets for edge in query["relations"]), query


def test_chunks_keep_utf8_boundaries_and_ranges():
    raw = ("函数😀\n" + "字" * 3000 + "\n").encode()
    for ranges in (split_ranges(raw), split_ranges(raw, fixed=True)):
        assert ranges[0][0] == 0 and ranges[-1][1] == len(raw)
        assert all(0 < b - a <= 2500 and raw[a:b].decode() for a, b in ranges)
        assert all(
            0 <= end - start <= 300 for (_, end), (start, _) in zip(ranges, ranges[1:])
        )


def test_fixed_source_graph_tools_and_sessions(tmp_path):
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    git(repo, "init", "--quiet")
    first = commit(
        repo,
        PYTHON
        | {
            "docs/guide.md": "inventory rules\n",
            "long.txt": "x" * 45000 + "终点\n",
            "mixed.txt": b"\xff\xfe" + "一\r\n二\r三\n".encode("utf-16-le"),
            "object.dat": b"\0\x01binary",
            "large.dat": b"x" * (1024 * 1024 + 1),
            "data.pointer": "version https://git-lfs.github.com/spec/v1\noid sha256:aa\nsize 40\n",
        },
    )
    snapshot = prepare(data, repo, first)
    with closing(Investigation(data, snapshot)) as cold:
        assert cold.coverage() == "index_not_ready"
        assert (
            cold.read_lines([dict(path="mixed.txt", start_line=2, end_line=3)])[
                "items"
            ][0]["text"]
            == "二\n三\n"
        )
        assert cold.list_files(path="large.dat")["items"][0]["state"] == "oversize"
        assert (
            cold.list_files(path="data.pointer")["items"][0]["state"] == "lfs_pointer"
        )
    next_commit = commit(repo, {"auth.py": "def replacement():\n    return None\n"})
    assert next_commit != first
    graph = build(data, snapshot)
    assert graph.is_file()
    assert build(data, snapshot) == graph
    with closing(Investigation(data, snapshot)) as inv:
        with closing(InvestigationSession(data, inv, "demo")) as session:
            assert set(session.registry.names()) == {
                "list_files",
                "find_text",
                "find_definitions",
                "query_relations",
                "read_lines",
                "explore_behavior",
            }
            report = session.call("find_text", {"text": "库存不足"}, "error-location")
            assert report["ok"] and report["result"]["items"][0]["line"] == 2
            assert (
                session.call("find_text", {"text": "库存不足"}, "error-location")
                == report
            )
            located = session.call("find_definitions", {"path": "auth.py", "line": 2})[
                "result"
            ]["items"][0]
            assert located["qualified_name"] == "auth.validate"
            relations = session.call(
                "query_relations",
                {
                    "symbol_id": located["symbol_id"],
                    "kinds": ["CALLS"],
                    "direction": "in",
                    "max_depth": 3,
                },
            )["result"]
            assert [edge["depth"] for edge in relations["relations"]] == [1, 1, 2]
            assert relations["relations"][0]["binding_basis"]["line"] == 1
            assert any(node["name"] == "entry" for node in relations["definitions"])
            exact = inv.explore_behavior("submit check", [], [], "")
            assert len(json_text(exact).encode()) <= MAX_BYTES
            assert exact["windows"]
            assert inv.read_lines(
                [{"path": "auth.py", "start_line": 2, "end_line": 2}]
            )["items"][0]["text"].endswith("库存不足')\n")
            request = {"path": "long.txt", "start_line": 1, "end_line": 1}
            pieces = []
            while True:
                read = inv.read_lines([request])["items"][0]
                pieces.append(read["text"])
                if not read["next_cursor"]:
                    break
                request["cursor"] = read["next_cursor"]
            assert "".join(pieces) == "x" * 45000 + "终点\n"
            assert session.call("list_files", {"path": "../escape"})["error"][
                "recoverable"
            ]
            assert not session.call("find_text", {"text": ""})["ok"]
        with closing(InvestigationSession(data, inv, "demo")) as recovered:
            assert len(recovered.history()) == 5
    replacement = prepare(data, repo, next_commit)
    with closing(Investigation(data, replacement)) as inv:
        with pytest.raises(
            ValueError, match="checkpoint_source_or_tool_contract_mismatch"
        ):
            InvestigationSession(data, inv, "demo")
    with closing(open_readonly(build(data, replacement))) as db:
        assert metadata(db)["reused"] >= 1


def test_branch_ambiguity_and_scope_shadowing():
    files = {
        "auth.py": b"def validate(): pass\ndef validate(code): pass\n",
        "checkout.py": b"from auth import validate as check\n"
        b"def ambiguous(): check()\ndef shadow(check): check()\n",
    }
    facts = {path: extract(path, source, "python") for path, source in files.items()}
    project = Project(
        "fixture",
        facts,
        {p: (len(v), v.count(b"\n") + 1) for p, v in files.items()},
        {},
    )
    ambiguous, shadowed = [
        project.resolve("checkout.py", ref)
        for ref in facts["checkout.py"].references
        if ref.kind == "CALLS"
    ]
    assert len(ambiguous.targets) == 2
    assert not shadowed.targets and shadowed.reason == "shadowed_or_dynamic"


def test_git_special_entries_and_interrupted_publication(tmp_path):
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    git(repo, "init", "--quiet")
    first = commit(repo, PYTHON)
    link = git(repo, "hash-object", "-w", "--stdin", data=b"auth.py").decode().strip()
    git(repo, "update-index", "--add", "--cacheinfo", f"120000,{link},link.py")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{first},vendor")
    git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "-qm",
        "special",
    )
    current = prepare(data, repo)
    with closing(Investigation(data, current)) as inv:
        assert inv.list_files(path="link.py")["items"][0]["state"] == "symlink"
        assert inv.list_files(path="vendor")["items"][0]["state"] == "submodule"

    def cancel(state, _identity):
        if state == "binding":
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        build(data, current, progress=cancel)
    assert not list((data / "indexes").glob("*.sqlite3"))
    assert not list((data / "indexes").glob("*.building"))
    build(data, current)
    with (
        closing(Investigation(data, current)) as inv,
        closing(InvestigationSession(data, inv, "cancel")) as session,
    ):

        def interrupted(_call):
            raise KeyboardInterrupt()

        original = session.dispatcher.execute
        session.dispatcher.execute = interrupted
        with pytest.raises(KeyboardInterrupt):
            session.call("list_files", {}, "interrupted")
        assert session.history()[0]["state"] == "cancelled"
        session.dispatcher.execute = original
        assert session.call("list_files", {}, "interrupted")["ok"]
        assert session.history()[0]["state"] == "settled"


def test_vector_sidecar_scope_fallback_and_blob_reuse(tmp_path):
    pytest.importorskip("sqlite_vec")

    class TestModel:
        dimension = 2
        identity = "two-dimensional-test-vectors"

        def embed(self, values, *, query=False):
            return [
                pack("<2f", 1, 0) if "inventory" in value else pack("<2f", 0, 1)
                for value in values
            ]

    model = TestModel()
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    git(repo, "init", "--quiet")
    commit(
        repo,
        {
            "docs/guide.md": "inventory availability\n",
            "main.py": "def lookup(): pass\n",
        },
    )
    first = prepare(data, repo)
    graph = build(data, first)
    with closing(Investigation(data, first, embedder=model)) as inv:
        assert (
            inv.explore_behavior("inventory")["retrieval"]["vector_state"]
            == "not_ready"
        )
    build_vectors(data, graph, model)
    with closing(Investigation(data, first, embedder=model)) as inv:
        result = inv.explore_behavior("inventory", path="docs")
        assert result["retrieval"]["vector_state"] == "ready"
        assert result["candidates"][0]["path"] == "docs/guide.md"
        assert len(json_text(result).encode()) <= MAX_BYTES
    commit(repo, {"main.py": "def updated(): pass\n"})
    second = prepare(data, repo)
    vectors = build_vectors(data, build(data, second), model)
    with closing(open_readonly(vectors)) as db:
        stats = metadata(db)
        assert stats["reused"] == stats["encoded"] == 1


def test_export_visibility_and_inheritance():
    files = {
        "lib.ts": b"function hidden() {} export default function validate() {} "
        b"export class Base {} export interface Contract {}",
        "checkout.ts": b"import check, { Base, Contract, hidden } from './lib'; "
        b"class Checkout extends Base implements Contract { "
        b"submit() { check(); hidden(); } }",
    }
    facts = {name: extract(name, raw, "typescript") for name, raw in files.items()}
    project = Project(
        "fixture", facts, {name: (len(raw), 1) for name, raw in files.items()}, {}
    )
    resolved = {
        ref.target: project.resolve("checkout.ts", ref)
        for ref in facts["checkout.ts"].references
        if ref.kind != "IMPORTS"
    }
    assert resolved["check"].targets[0].qualified == "lib.validate"
    assert not resolved["hidden"].targets
    assert [resolved[name].targets[0].qualified for name in ("Base", "Contract")] == [
        "lib.Base",
        "lib.Contract",
    ]


def test_implicit_receiver_and_reassignment():
    raw = b"class A:\n    def helper(self): pass\n    def run(self): self.helper()\n    def alias(self):\n        self = other\n        self.helper()\n"
    facts = extract("a.py", raw, "python")
    project = Project("fixture", {"a.py": facts}, {"a.py": (len(raw), 7)}, {})
    first, second = (
        project.resolve("a.py", ref) for ref in facts.references if ref.kind == "CALLS"
    )
    assert first.targets[0].qualified == "a.A.helper"
    assert not second.targets and second.reason == "shadowed_or_dynamic"


def test_find_text_regex_files_mode_read_lines_batch_and_explore_related(tmp_path):
    from repoagent.graph_v3.evidence import project_source
    from repoagent.graph_v3.tools import READ_BATCH_MAX_BYTES, READ_ITEM_MAX_BYTES

    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    git(repo, "init", "--quiet")
    files = {
        f"pkg/mod{i}.py": (
            f"def version_gate_{i}():\n"
            f"    # minimum_version check {i}\n"
            f"    return 'TOKEN_{i}' + '{'a' * 9000}'\n"
        )
        for i in range(9)
    }
    files["tests/test_version_gate.py"] = (
        "def test_minimum_version():\n    assert 'MINIMUM_VERSION'.lower() == 'minimum_version'\n"
    )
    files["giant.txt"] = "z" * 25_000 + "\n"
    snap = prepare(data, repo, commit(repo, files))
    build(data, snap)
    with (
        closing(Investigation(data, snap)) as inv,
        closing(InvestigationSession(data, inv, "p2tools")) as session,
    ):
        # 1. find_text output_mode='files' + regex + case_sensitive=False
        res_files = session.call(
            "find_text",
            {
                "text": r"minimum_version|TOKEN_[0-2]",
                "regex": True,
                "case_sensitive": False,
                "output_mode": "files",
            },
        )
        assert res_files["ok"], res_files
        assert res_files["result"]["output_mode"] == "files"
        by_path = {item["path"]: item for item in res_files["result"]["items"]}
        assert "tests/test_version_gate.py" in by_path
        assert by_path["tests/test_version_gate.py"]["match_count"] == 3
        assert by_path["pkg/mod0.py"]["match_count"] == 2
        assert len(by_path) == 10

        # Invalid regex returns recoverable error instead of crashing
        bad_rx = session.call("find_text", {"text": "[unclosed", "regex": True})
        assert not bad_rx["ok"] and bad_rx["error"]["recoverable"]

        # 2. read_lines allows >16KB total across a batch while capping any single giant item at 16KB
        batch = inv.read_lines(
            [
                {"path": "pkg/mod0.py", "start_line": 1, "end_line": 3},
                {"path": "pkg/mod1.py", "start_line": 1, "end_line": 3},
                {"path": "pkg/mod2.py", "start_line": 1, "end_line": 3},
            ]
        )["items"]
        assert all(item["status"] == "matched" and item["next_cursor"] is None for item in batch)
        total_bytes = sum(len(item["text"].encode()) for item in batch)
        assert READ_ITEM_MAX_BYTES < total_bytes <= READ_BATCH_MAX_BYTES

        giant = inv.read_lines([{"path": "giant.txt", "start_line": 1, "end_line": 1}])["items"][0]
        assert len(giant["text"].encode()) == READ_ITEM_MAX_BYTES and giant["next_cursor"] is not None

        # 3. explore_behavior respects MAX_BYTES, widens files to 6, surfaces related_files, and projects cleanly
        exp = session.call("explore_behavior", {"question": "minimum_version version_gate"})
        assert exp["ok"], exp
        payload = exp["result"]
        assert len(json_text(payload).encode()) <= MAX_BYTES + 256
        assert len({w["path"] for w in payload["windows"]}) <= 6
        assert isinstance(payload["related_files"], list) and len(payload["related_files"]) >= 1
        assert not ({r["path"] for r in payload["related_files"]} & {w["path"] for w in payload["windows"]})
        projected, groups = project_source(inv, "explore_behavior", payload)
        assert projected["related_files"] == payload["related_files"]
        assert groups


def test_batch1_explore_in_hop_vector_keywords_and_wider_window(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.explore import discover
    from repoagent.graph_v3.index import build
    from repoagent.graph_v3.session import InvestigationSession
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_b1"
    (repo / "pkg").mkdir(parents=True)
    # Long 34-line core function so we verify widened window (>24 lines) captures body lines.
    body_lines = "\n".join(f"    acc += {i}" for i in range(1, 30))
    (repo / "pkg" / "core.py").write_text(
        "class BaseEngine:\n"
        "    def run_hook(self, value):\n"
        "        acc = value\n"
        f"{body_lines}\n"
        "        if acc > 100:\n"
        "            return acc\n"
        "        return 0\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "caller.py").write_text(
        "from pkg.core import BaseEngine\n\n"
        "class CustomEngine(BaseEngine):\n"
        "    def trigger(self):\n"
        "        return self.run_hook(42)\n",
        encoding="utf-8",
    )
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with (
        closing(Investigation(root, snap)) as inv,
        closing(InvestigationSession(root, inv, "b1-test")) as session,
    ):
        # 1. explore_behavior walks 1-hop 'in' to surface subclass CustomEngine from BaseEngine anchor,
        # and returns >24 lines for the core window without truncating early.
        exp = session.call(
            "explore_behavior",
            {"question": "BaseEngine", "keywords": ["run_hook"]},
        )
        assert exp["ok"], exp
        res = exp["result"]
        rel_kinds = {r["kind"] for r in res["relations"]}
        assert "INHERITS" in rel_kinds
        all_paths = {w["path"] for w in res["windows"]} | {r["path"] for r in res["related_files"]}
        assert "pkg/caller.py" in all_paths
        core_lines = {
            row["line"]
            for w in res["windows"]
            if w["path"] == "pkg/core.py"
            for row in w["lines"]
        }
        assert len(core_lines) > 25 and 33 in core_lines

        # 2. discover() passes keywords together with question into vector search.
        seen_queries = []

        class StubVector:
            def search(self, query, scope, limit):
                seen_queries.append((query, scope, limit))
                return [], "ready"

        inv.vector = StubVector()
        discover(inv, "核心钩子如何工作", ["BaseEngine", "run_hook"], "", use_vectors=True)
        assert seen_queries and "BaseEngine" in seen_queries[0][0] and "run_hook" in seen_queries[0][0]


def test_batch2_bindings_mixin_inheritance_cls_and_init_reexport(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.index import build
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_b2"
    (repo / "pkg" / "sub").mkdir(parents=True)
    (repo / "pkg" / "sub" / "mixin.py").write_text(
        "class RouteMixin:\n"
        "    def add_route(self, path):\n"
        "        return path\n\n"
        "    @classmethod\n"
        "    def default_prefix(cls):\n"
        "        return '/api'\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "__init__.py").write_text(
        "from .sub.mixin import RouteMixin\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "app.py").write_text(
        "from pkg import RouteMixin\n\n"
        "class App(RouteMixin):\n"
        "    @classmethod\n"
        "    def create(cls):\n"
        "        return cls.default_prefix()\n\n"
        "    def mount(self):\n"
        "        return self.add_route('/v1')\n",
        encoding="utf-8",
    )
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with closing(Investigation(root, snap)) as inv:
        mount_id = inv.find_definitions(name="mount", path="pkg/app.py")["items"][0]["symbol_id"]
        create_id = inv.find_definitions(name="create", path="pkg/app.py")["items"][0]["symbol_id"]
        app_id = inv.find_definitions(name="App", path="pkg/app.py")["items"][0]["symbol_id"]

        # 1. App inherits RouteMixin across pkg/__init__.py re-export.
        bases = inv.query_relations(app_id, direction="out", kinds=["INHERITS"])
        assert any(n["name"] == "RouteMixin" and n["path"] == "pkg/sub/mixin.py" for n in bases["definitions"])

        # 2. self.add_route() resolves to inherited RouteMixin.add_route.
        mount_calls = inv.query_relations(mount_id, direction="out", kinds=["CALLS"])
        assert any(n["name"] == "add_route" and n["path"] == "pkg/sub/mixin.py" for n in mount_calls["definitions"])

        # 3. cls.default_prefix() resolves to inherited RouteMixin.default_prefix.
        create_calls = inv.query_relations(create_id, direction="out", kinds=["CALLS"])
        assert any(
            n["name"] == "default_prefix" and n["path"] == "pkg/sub/mixin.py"
            for n in create_calls["definitions"]
        )


def test_explore_and_graph_priority_ranking_and_paired_relations(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.explore import MAX_BYTES
    from repoagent.graph_v3.index import build, json_text
    from repoagent.graph_v3.session import InvestigationSession
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_prio"
    (repo / "src" / "mycore").mkdir(parents=True)
    (repo / "examples").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    # Core module with Engine, SignalRouter, and 20 outgoing helper calls to generate many definitions.
    (repo / "src" / "mycore" / "__init__.py").write_text("", encoding="utf-8")
    helpers = "\n".join(
        f"def helper_{i}(x):\n"
        f"    padding_{i} = 'core_helper_body_' + str(x)\n"
        f"    return padding_{i}\n"
        for i in range(20)
    )
    helper_calls = "\n".join(f"        helper_{i}(value)" for i in range(20))
    (repo / "src" / "mycore" / "helpers.py").write_text(helpers, encoding="utf-8")
    (repo / "src" / "mycore" / "engine.py").write_text(
        "from mycore.helpers import "
        + ", ".join(f"helper_{i}" for i in range(20))
        + "\n\n"
        "class Engine:\n"
        "    def dispatch(self, value):\n"
        f"{helper_calls}\n"
        "        return value\n\n"
        "class SignalRouter:\n"
        "    def register(self, name):\n"
        "        return name\n",
        encoding="utf-8",
    )
    (repo / "src" / "mycore" / "runner.py").write_text(
        "from mycore.engine import Engine, SignalRouter\n\n"
        "class WorkerEngine(Engine):\n"
        "    def boot(self):\n"
        "        return self.dispatch(1)\n\n"
        "class CustomRouter(SignalRouter):\n"
        "    pass\n\n"
        "def wire_signals():\n"
        "    router = SignalRouter()\n"
        "    return router.register('boot')\n",
        encoding="utf-8",
    )

    # Many examples/ files (alphabetically before src/) importing/calling Engine and defining generic version().
    for i in range(15):
        (repo / "examples" / f"demo_{i:02d}.py").write_text(
            "from mycore.engine import Engine\n\n"
            f"class EngineDemo{i}:\n"
            "    def version(self):\n"
            f"        return Engine().dispatch({i})\n"
            + ("class Engine:\n    pass\n" if i == 0 else ""),
            encoding="utf-8",
        )

    # tests/ with internal helper imports (must NOT spoof core_roots) + external import of src.
    (repo / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "tests" / "helpers.py").write_text(
        "def make_case(x):\n    return x\n", encoding="utf-8"
    )
    for i in range(4):
        (repo / "tests" / f"test_case_{i}.py").write_text(
            "from mycore.engine import Engine\n"
            "from tests.helpers import make_case\n\n"
            f"def test_engine_{i}():\n"
            f"    return Engine().dispatch(make_case({i}))\n",
            encoding="utf-8",
        )

    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with (
        closing(Investigation(root, snap)) as inv,
        closing(InvestigationSession(root, inv, "prio-test")) as session,
    ):
        # 1. Cross-root coreness identifies 'src' only (immune to tests/ internal edges and examples/).
        assert inv.core_roots() == frozenset({"src"})

        # 2. find_definitions(name='Engine') ranks src/mycore/engine.py ahead of examples/demo_00.py.
        defs = inv.find_definitions(name="Engine")["items"]
        assert defs[0]["path"] == "src/mycore/engine.py"

        # 3. query_relations(in) puts same-subtree src/mycore/runner.py behavioral edge before examples/ imports.
        engine_id = defs[0]["symbol_id"]
        in_res = inv.query_relations(engine_id, direction="in", kinds=["CALLS", "IMPORTS", "INHERITS"])
        assert in_res["relations"]
        assert in_res["relations"][0]["path"] == "src/mycore/runner.py"
        assert in_res["relations"][0]["kind"] in {"CALLS", "INHERITS"}

        # 4. Multi-origin walk round-robin prevents hub Engine from starving SignalRouter under small edge_limit.
        router_id = inv.find_definitions(name="SignalRouter", path="src/mycore/engine.py")["items"][0]["symbol_id"]
        in_edges, _, _, _, _ = inv.walk(
            [engine_id, router_id],
            ("CALLS", "INHERITS"),
            "in",
            1,
            node_limit=32,
            edge_limit=6,
        )
        assert any(e["target"] == router_id for e in in_edges)
        assert any(e["target"] == engine_id for e in in_edges)

        # 5. explore_behavior suppresses generic 'version' flood, keeps SignalRouter in anchors,
        # never starves relations (including in-edges), and guarantees relation endpoint closure.
        exp = session.call(
            "explore_behavior",
            {"question": "How does Engine version dispatch work with SignalRouter?"},
        )
        assert exp["ok"], exp
        res = exp["result"]
        assert len(json_text(res).encode()) <= MAX_BYTES
        anchor_names = [a["name"] for a in res["anchors"]]
        assert "SignalRouter" in anchor_names
        assert "Engine" in anchor_names
        assert anchor_names.count("version") == 0
        assert len(res["relations"]) >= 2
        assert any(r["kind"] == "INHERITS" and r["path"] == "src/mycore/runner.py" for r in res["relations"])
        available = {n["symbol_id"] for n in res["anchors"] + res["definitions"]}
        assert all(r["source"] in available and r["target"] in available for r in res["relations"])
        assert not ({r["path"] for r in res["related_files"]} & {w["path"] for w in res["windows"]})


def test_find_text_regex_hint_on_empty_literal_match(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.index import build
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_rx_hint"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def run_alpha():\n"
        "    tag = 'lit|match'\n"
        "    return tag\n\n"
        "def run_beta():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with closing(Investigation(root, snap)) as inv:
        # 1. Alternation or regex metacharacters with 0 literal hits emit a deterministic hint.
        alt = inv.find_text("run_alpha|run_beta")
        assert alt["items"] == [] and "regex=true" in alt.get("hint", "")

        esc = inv.find_text(r"def\s+run_alpha")
        assert esc["items"] == [] and "regex=true" in esc.get("hint", "")

        # 2. Plain missing literals, spaced bitwise OR, or matched literals never emit hint.
        plain = inv.find_text("does_not_exist_anywhere")
        assert plain["items"] == [] and "hint" not in plain

        spaced = inv.find_text("flag_a | flag_b")
        assert spaced["items"] == [] and "hint" not in spaced

        literal_hit = inv.find_text("lit|match")
        assert len(literal_hit["items"]) == 1 and "hint" not in literal_hit

        # 3. Explicit regex=True finds both functions with no hint.
        rx = inv.find_text("run_alpha|run_beta", regex=True)
        assert len(rx["items"]) == 2 and "hint" not in rx


def test_ts_barrel_reexport_resolution(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.index import build
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_ts_barrel"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "service.ts").write_text(
        "export class Service {\n"
        "  run(): number {\n"
        "    return 42;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "utils.ts").write_text(
        "export function helper(x: number): number {\n"
        "  return x + 1;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "index.ts").write_text(
        "export { Service as ApiService } from './service';\n"
        "export * from './utils';\n",
        encoding="utf-8",
    )
    (repo / "src" / "app.ts").write_text(
        "import { ApiService, helper } from './index';\n"
        "export function main(): number {\n"
        "  const svc = new ApiService();\n"
        "  return helper(svc.run());\n"
        "}\n",
        encoding="utf-8",
    )
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with closing(Investigation(root, snap)) as inv:
        main_id = inv.find_definitions(name="main", path="src/app.ts")["items"][0]["symbol_id"]
        helper_id = inv.find_definitions(name="helper", path="src/utils.ts")["items"][0]["symbol_id"]
        service_id = inv.find_definitions(name="Service", path="src/service.ts")["items"][0]["symbol_id"]

        # Direct CALLS from main -> helper resolved through `export * from './utils'`
        main_out = inv.query_relations(main_id, kinds=["CALLS"], direction="out")
        assert any(r["target"] == helper_id for r in main_out["relations"]), main_out

        # File-level IMPORTS from src/app.ts bind through named alias & star barrel re-exports
        app_file_id = inv.graph.execute(
            "SELECT id FROM node WHERE path='src/app.ts' AND kind='file'"
        ).fetchone()["id"]
        app_imp = inv.query_relations(app_file_id, kinds=["IMPORTS"], direction="out")
        imp_targets = {r["target"] for r in app_imp["relations"]}
        assert service_id in imp_targets, app_imp
        assert helper_id in imp_targets, app_imp


def test_explore_behavior_class_seed_bridges_methods(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.index import build
    from repoagent.graph_v3.session import InvestigationSession
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_class_bridge"
    (repo / "src" / "mycore").mkdir(parents=True)
    (repo / "src" / "mycore" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "mycore" / "process.py").write_text(
        "def spawn_worker(name):\n"
        "    return f'worker:{name}'\n\n"
        "def drain_queue(items):\n"
        "    return list(items)\n",
        encoding="utf-8",
    )
    (repo / "src" / "mycore" / "manager.py").write_text(
        "from mycore.process import spawn_worker, drain_queue\n\n"
        "class WorkerManager:\n"
        "    def __init__(self, workers):\n"
        "        self.workers = workers\n\n"
        "    def manage(self):\n"
        "        launched = [spawn_worker(w) for w in self.workers]\n"
        "        return drain_queue(launched)\n",
        encoding="utf-8",
    )
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with closing(Investigation(root, snap)) as inv:
        session = InvestigationSession(snap, inv)
        # Question names only the class WorkerManager (not its method 'manage').
        exp = session.call(
            "explore_behavior",
            {"question": "How does WorkerManager supervise worker lifecycle?"},
        )
        assert exp["ok"], exp
        res = exp["result"]
        def_by_id = {n["symbol_id"]: n for n in res["anchors"] + res["definitions"]}
        called_targets = {
            def_by_id[r["target"]]["name"]
            for r in res["relations"]
            if r["kind"] == "CALLS" and r["target"] in def_by_id
        }
        assert "spawn_worker" in called_targets, res["relations"]
        assert "drain_queue" in called_targets, res["relations"]
        # Endpoint closure invariant still holds strictly.
        assert all(r["source"] in def_by_id and r["target"] in def_by_id for r in res["relations"])


def test_find_definitions_include_source_and_omitted_gap_markers(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.explore import MAX_BYTES
    from repoagent.graph_v3.index import build, json_text
    from repoagent.graph_v3.session import InvestigationSession
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_def_src_gaps"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "pkg" / "auth.py").write_text(
        "def build_headers(token):\n"
        "    return {'X-Auth-Token': token}\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "client.py").write_text(
        "from pkg.auth import build_headers\n\n"
        "class Client:\n"
        "    def __init__(self, token):\n"
        "        self.token = token\n"
        "        self.ready = True\n"
        "        self.retries = 3\n\n"
        "    def create_session(self):\n"
        "        headers = build_headers(self.token)\n"
        "        return {'headers': headers}\n\n"
        "    def submit(self, payload):\n"
        "        sess = self.create_session()\n"
        "        return sess, payload\n",
        encoding="utf-8",
    )
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with closing(Investigation(root, snap)) as inv:
        # 1. name + include_source=True returns source body + compact relations_summary.
        res = inv.find_definitions(name="create_session", include_source=True)
        assert len(res["items"]) == 1
        item = res["items"][0]
        assert item["source"]["status"] == "matched"
        assert "build_headers(self.token)" in item["source"]["text"]
        assert item["source"]["truncated"] is False
        rel_sum = item.get("relations_summary") or {}
        assert any("build_headers" in x for x in rel_sum.get("out", [])), rel_sum
        assert any("submit" in x for x in rel_sum.get("in", [])), rel_sum

        # 2. path-only outline mode ignores include_source cleanly.
        outline = inv.find_definitions(path="src/pkg/client.py", include_source=True)
        assert "source_note" in outline
        assert all("source" not in it for it in outline["items"])

        # 3. read_lines skipping middle method reports Client.create_session as first omitted_symbols gap!
        rl = inv.read_lines(
            [
                {"path": "src/pkg/client.py", "start_line": 3, "end_line": 7},
                {"path": "src/pkg/client.py", "start_line": 13, "end_line": 15},
            ]
        )
        omitted = (rl.get("omitted_symbols") or {}).get("src/pkg/client.py") or []
        assert omitted and omitted[0].startswith("Client.create_session:9-11"), omitted

        # 4. explore_behavior broad vs focused mode (symbol_ids / path) stays within budgets.
        from repoagent.graph_v3.explore import FOCUSED_MAX_BYTES

        session = InvestigationSession(root, inv)
        exp = session.call(
            "explore_behavior",
            {"question": "How does Client authenticate sessions and submit payloads?"},
        )
        assert exp["ok"], exp
        assert exp["result"]["mode"] == "broad"
        assert len(json_text(exp["result"]).encode()) <= MAX_BYTES

        exp_focused = InvestigationSession(root, inv).call(
            "explore_behavior",
            {
                "question": "How does create_session build headers?",
                "symbol_ids": [item["symbol_id"]],
            },
        )
        assert exp_focused["ok"], exp_focused
        assert exp_focused["result"]["mode"] == "focused"
        assert len(json_text(exp_focused["result"]).encode()) <= FOCUSED_MAX_BYTES
        win_text = "\n".join(
            row["text"]
            for w in exp_focused["result"]["windows"]
            for row in w["lines"]
        )
        assert "build_headers(self.token)" in win_text

        exp_scoped = session.call(
            "explore_behavior",
            {
                "question": "How are auth headers built?",
                "path": "src/pkg/auth.py",
            },
        )
        assert exp_scoped["ok"], exp_scoped
        assert exp_scoped["result"]["mode"] == "focused"
        assert len(json_text(exp_scoped["result"]).encode()) <= FOCUSED_MAX_BYTES

        # 5. Second explore_behavior in same session auto-switches to focused mode,
        # deduplicates already-shown lines, and emits follow_up_hint on broad first call.
        assert "follow_up_hint" in exp["result"]
        assert "E#" in exp["result"]["follow_up_hint"]
        exp_followup = session.call(
            "explore_behavior",
            {
                "question": "What does Client.submit do with payload?",
                "keywords": ["submit", "payload"],
            },
        )
        assert exp_followup["ok"], exp_followup
        assert exp_followup["result"]["mode"] == "focused"
        assert len(json_text(exp_followup["result"]).encode()) <= FOCUSED_MAX_BYTES
        first_lines = {
            (w["path"], row["line"])
            for w in exp["result"]["windows"]
            for row in w["lines"]
        }
        followup_lines = {
            (w["path"], row["line"])
            for w in exp_followup["result"]["windows"]
            for row in w["lines"]
        }
        assert not (first_lines & followup_lines), "follow-up explore should skip already-shown lines"


def test_explore_behavior_caps_same_basename_window_slots(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.index import build
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_same_basename"
    for sub in ("a", "b", "c", "d"):
        p = repo / "pkg" / sub
        p.mkdir(parents=True)
        (p / "base_registry.py").write_text(
            f"class BaseRegistry_{sub}:\n    def register(self, item):\n        return ('{sub}', item)\n",
            encoding="utf-8",
        )
    (repo / "pkg" / "parser.py").write_text(
        "def parse_registry_config(raw):\n    return {'parsed': raw}\n",
        encoding="utf-8",
    )
    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with closing(Investigation(root, snap)) as inv:
        res = inv.explore_behavior(
            "How do BaseRegistry and parser handle registry config?",
            keywords=["BaseRegistry", "register", "parser"],
        )
        win_files = {w["path"] for w in res["windows"]}
        same_base = [p for p in win_files if p.endswith("/base_registry.py")]
        assert len(same_base) <= 2, f"Expected <=2 base_registry.py slots, got {same_base}"
        assert "pkg/parser.py" in win_files, f"Expected pkg/parser.py in {win_files}"


def test_explore_behavior_local_map_sibling_classes_and_coupled_families(tmp_path):
    from contextlib import closing

    from repoagent.graph_v3.explore import MAX_BYTES
    from repoagent.graph_v3.index import build, json_text
    from repoagent.graph_v3.source import prepare
    from repoagent.graph_v3.tools import Investigation

    repo = tmp_path / "repo_local_map"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    # Large multi-class file where FarSibling sits >200 lines away from SectionReader
    filler = "\n".join(f"    # pad line {i}" for i in range(210))
    (repo / "src" / "pkg" / "config.py").write_text(
        "class SetenvDict:\n"
        "    def resolve(self, key):\n"
        "        return key\n\n"
        "class PaddingHelper:\n"
        f"{filler}\n"
        "    def noop(self):\n"
        "        return None\n\n"
        "class SectionReader:\n"
        "    def expand_value(self, raw):\n"
        "        return raw.strip()\n",
        encoding="utf-8",
    )
    # Coupled inheritance family: Client -> BaseSolver <- (StructuredSolver, UnstructuredSolver)
    (repo / "src" / "pkg" / "solver.py").write_text(
        "class BaseSolver:\n"
        "    def sample(self):\n"
        "        return []\n\n"
        "class StructuredSolver(BaseSolver):\n"
        "    pass\n\n"
        "class UnstructuredSolver(BaseSolver):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "client.py").write_text(
        "from pkg.solver import StructuredSolver, UnstructuredSolver\n\n"
        "class Client:\n"
        "    def pick(self, structured=True):\n"
        "        return StructuredSolver() if structured else UnstructuredSolver()\n",
        encoding="utf-8",
    )
    # Same-name subclasses in distinct modules + a test subclass that must be excluded
    (repo / "src" / "pkg" / "qpu.py").write_text(
        "from pkg.client import Client as BaseClient\n\nclass Client(BaseClient):\n    pass\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "hybrid.py").write_text(
        "from pkg.client import Client as BaseClient\n\nclass Client(BaseClient):\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_client.py").write_text(
        "from pkg.client import Client\n\nclass MockClient(Client):\n    pass\n",
        encoding="utf-8",
    )
    # Isolated single-function file for zero-noise check
    (repo / "src" / "pkg" / "qasm.py").write_text(
        "def serialize_openqasm(op):\n"
        "    if op == 'MidMeasureMP':\n"
        "        raise ValueError('unsupported op')\n"
        "    return str(op)\n",
        encoding="utf-8",
    )
    # Generic exception hierarchy: omitted on non-error queries, included on error queries.
    (repo / "src" / "pkg" / "errors.py").write_text(
        "class PkgError(Exception):\n    pass\n\n"
        "class AuthError(PkgError):\n    pass\n\n"
        "class RateLimitError(PkgError):\n    pass\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "runner.py").write_text(
        "from pkg.errors import AuthError, RateLimitError\n\n"
        "def execute_request(flag):\n"
        "    if flag == 1:\n"
        "        raise AuthError('denied')\n"
        "    if flag == 2:\n"
        "        raise RateLimitError('slow down')\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )

    git(repo, "init")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")

    root = tmp_path / "data"
    snap = prepare(root, repo)
    build(root, snap)

    with closing(Investigation(root, snap)) as inv:
        # 1. Large multi-class file surfaces distant sibling SetenvDict (>200 lines away).
        r_cfg = inv.explore_behavior(
            "How does SectionReader expand_value work?",
            keywords=["SectionReader", "expand_value"],
        )
        assert len(json_text(r_cfg).encode()) <= MAX_BYTES
        fc = (r_cfg.get("local_map") or {}).get("file_classes") or {}
        assert "src/pkg/config.py" in fc, r_cfg.get("local_map")
        assert any(item.startswith("SetenvDict:") for item in fc["src/pkg/config.py"]), fc

        # 2. Hitting Client surfaces both disambiguated Client family (no MockClient) and coupled BaseSolver family.
        r_cli = inv.explore_behavior(
            "What is the Client specialization hierarchy and solver selection?",
            keywords=["Client", "pick"],
        )
        assert len(json_text(r_cli).encode()) <= MAX_BYTES
        fams = (r_cli.get("local_map") or {}).get("coupled_families") or []
        joined = "\n".join(fams)
        assert "BaseSolver" in joined and "StructuredSolver" in joined and "UnstructuredSolver" in joined, fams
        assert "qpu.Client" in joined and "hybrid.Client" in joined, fams
        assert "MockClient" not in joined, fams

        # 3. Localized single-function query emits no noisy local_map.
        r_qasm = inv.explore_behavior(
            "Where is ValueError raised for MidMeasureMP in serialize_openqasm?",
            keywords=["serialize_openqasm", "MidMeasureMP"],
            path="src/pkg/qasm.py",
        )
        assert "local_map" not in r_qasm, r_qasm.get("local_map")

        # 4. Pure exception hierarchies are suppressed unless the question asks about errors/exceptions.
        r_run_plain = inv.explore_behavior(
            "How does execute_request dispatch flag?",
            keywords=["execute_request"],
            path="src/pkg/runner.py",
        )
        assert "local_map" not in r_run_plain, r_run_plain.get("local_map")
        r_run_err = inv.explore_behavior(
            "What exceptions does execute_request raise on failure?",
            keywords=["execute_request"],
            path="src/pkg/runner.py",
        )
        err_fams = (r_run_err.get("local_map") or {}).get("coupled_families") or []
        assert any("PkgError" in fam and "AuthError" in fam for fam in err_fams), err_fams




