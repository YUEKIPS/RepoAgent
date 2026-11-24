import copy
import json
import tempfile
import unittest
from pathlib import Path

from kernel import build_graph, compile_lookup
from prepare import child, digest, extract_windows
from schema import owl_document, validate


SPAN = ["settings.py", 3, 4]
CASE = {"question_id": "Q001", "repo": "owner/example", "commit": "a" * 40,
        "excerpts": [{"path": SPAN[0], "start_line": 1, "end_line": 5}]}
REQUEST = {"messages": [{}, {"content": json.dumps({"examples": [CASE]})}]}
DRAFT = {
    "requirements": ["Trace overrides"], "gaps": [],
    "entities": [{"name": "Setting", "identity": "key",
                  "properties": [{"name": "key", "type": "string"}]}],
    "relations": [{"name": "overrides", "source": "Setting", "target": "Setting", "conditional": True}],
    "design_evidence": [{"element": name, "question_id": "Q001", "path": SPAN[0],
                         "start_line": 3, "end_line": 4} for name in ["Setting", "overrides"]],
}


class PilotTests(unittest.TestCase):
    def test_extraction_checks_source_bytes_and_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "content").mkdir()
            raw = b"first\r\nsecond\r\n"
            (root / "content" / "settings.py").write_bytes(raw)
            manifest = {"state": "PARTIAL", "commit": CASE["commit"],
                        "files": [{"path": "settings.py", "status": "parsed", "sha256": digest(raw)}]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(extract_windows(root, CASE["commit"], [["settings.py", 2, 2]])[0]["content"], "second")
            with self.assertRaisesRegex(ValueError, "commit/state"):
                extract_windows(root, "b" * 40, [["settings.py", 2, 2]])
            (root / "content" / "settings.py").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                extract_windows(root, CASE["commit"], [["settings.py", 2, 2]])
            for name in ["../outside", "C:secret", "/absolute", "dir\\file"]:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    child(root, name)

    def test_schema_checks_endpoints_and_evidence_then_exports_owl(self):
        validate(DRAFT, REQUEST)
        self.assertIsNotNone(owl_document(DRAFT).getroot().find("HasKey"))
        draft = copy.deepcopy(DRAFT)
        draft["relations"][0]["source"] = "Missing"
        with self.assertRaisesRegex(ValueError, "endpoint"):
            validate(draft, REQUEST)
        draft = copy.deepcopy(DRAFT)
        draft["design_evidence"][0]["end_line"] = 6
        with self.assertRaisesRegex(ValueError, "outside"):
            validate(draft, REQUEST)

    def test_reviewed_schema_keeps_evidence_from_previous_round(self):
        fresh = {**CASE, "question_id": "Q002"}
        request = {"messages": [{}, {"content": json.dumps({
            "examples": [fresh], "prior_evidence": [CASE],
        })}]}
        validate(DRAFT, request)
        request["messages"][1]["content"] = json.dumps({"examples": [fresh]})
        with self.assertRaisesRegex(ValueError, "outside the modelling input"):
            validate(DRAFT, request)

    def test_graph_deduplicates_with_condition_and_separates_absence(self):
        chunk = {
            "repo": CASE["repo"], "commit": CASE["commit"],
            "entities": [{"type": "Setting", "properties": {"key": k}, "evidence": [SPAN]}
                         for k in ("env", "default")],
            "relations": [{"type": "overrides", "source_id": "env", "target_id": "default",
                           "condition": "if present", "evidence": [SPAN]}],
        }
        graph = build_graph(DRAFT, CASE, [chunk, copy.deepcopy(chunk)])
        self.assertEqual(len(graph["nodes"]), 2)
        lookup = compile_lookup(graph, DRAFT, {"relation": "overrides", "direction": "out"})
        self.assertEqual(len(lookup("env")["matches"]), 1)
        match = lookup("env")["matches"][0]
        self.assertEqual(match["condition"], "if present")
        self.assertEqual(match["applicability"], "check_source")
        self.assertEqual(lookup("untested")["evidence_status"], "missing")
        with self.assertRaisesRegex(ValueError, "source identity"):
            build_graph(DRAFT, CASE, [{**chunk, "commit": "b" * 40}])
        chunk["relations"][0]["evidence"] = [["settings.py", 4, 20]]
        with self.assertRaisesRegex(ValueError, "outside"):
            build_graph(DRAFT, CASE, [chunk])


class EntityListingTest(unittest.TestCase):
    def test_list_entities_by_type_and_page(self):
        from configuration_tools import list_entities_tool

        draft = {"entities": [{"name": kind} for kind in ("Operation", "Setting", "Empty")]}
        graph = {"nodes": {
            ("Operation", "getbool"): {("operationName", "Boolean check"): set()},
            ("Operation", "getpath"): {("operationName", "Filesystem path"): set()},
            ("Operation", "parse_value"): {("operationName", "Read value"): set()},
            ("Setting", "getbool"): {},
        }}
        listing = list_entities_tool(graph, draft)
        first = listing("Operation", limit=2)
        second = listing("Operation", limit=2, cursor=first["next_cursor"])
        self.assertEqual([r["entity_id"] for r in first["items"]], ["getbool", "getpath"])
        self.assertEqual([r["entity_id"] for r in second["items"]], ["parse_value"])
        self.assertTrue(first["truncated"])
        self.assertIsNone(second["next_cursor"])
        self.assertEqual(listing("Empty")["total"], 0)
        self.assertEqual(listing("Operation", query="getbool")["match_kind"], "exact_id")
        self.assertEqual(listing("Operation", query="getbol")["match_kind"], "near_spelling")
        self.assertEqual(listing("Operation", query="Boolean check")["items"][0]["entity_id"], "getbool")
        self.assertEqual(listing("Operation", query="unrelated")["items"], [])
        with self.assertRaisesRegex(ValueError, "Unknown entity type"):
            listing("Other")


if __name__ == "__main__":
    unittest.main()
