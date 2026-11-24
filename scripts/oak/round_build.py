"""Prepare a fresh OaK construction batch and carry audited feedback into its schema request."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from benchmark import CONSTRUCTION_MODES, OAK_ONLY, answer_modes, encoded, write_new
from model_api import DEFAULT_KEYS, DEFAULT_PROFILES, answer_config_fields, load_profiles
from prepare import child, digest, make_request, read_json
from schema import records, require, validate

REVISION = """Revise the shared, source-grounded ontology for repository questions about
configuration processing and conditional or failure paths. Read the previous schema,
the reviewed schema feedback, and the new examples. Preserve valid definitions and
their evidence, and revise only what the cases or feedback justify. Represent
repository-specific conditions as graph data. Support reusable configuration, validation,
and fallback investigations. Do not solve the example questions or write functions."""


CONFIGURATION_REVISION = """Revise the shared, source-grounded ontology for repository questions
about how a configuration value is determined and consumed. Read the previous schema,
the reviewed schema feedback, and the new examples. Support configuration sources,
defaults, effective values, precedence and override conditions, and use sites across files.
Include an execution or fallback branch when it changes the source, effective value,
or consumer. Preserve valid reusable definitions and evidence, and revise only what
the examples or feedback justify. Do not solve the example questions or write functions."""


def sample(dataset, pool, seed):
    raw = dataset.read_bytes()
    require(pool["dataset_sha256"] == digest(raw), "Construction pool dataset mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == 260, "Expected the pinned 260-question dataset")
    buckets = defaultdict(list)
    seen = set()
    for item in records(pool["candidates"], {"row", "family"}, "pool candidate"):
        row, family = item["row"], item["family"]
        require(type(row) is int and 1 <= row <= len(rows) and row not in seen, "Invalid or duplicate candidate row")
        require(isinstance(family, str) and family.strip(), "Invalid investigation family")
        seen.add(row)
        buckets[family].append(row)
    draw = random.Random(seed)
    chosen, used_repos = [], set()
    for family, candidates in sorted(buckets.items()):
        count = math.ceil(len(candidates) / 5)
        selected = 0
        for number in draw.sample(sorted(candidates), len(candidates)):
            row = rows[number - 1]
            if row["repo"] in used_repos:
                continue
            used_repos.add(row["repo"])
            chosen.append({"row": number, "family": family, "repo": row["repo"], "commit": row["commit_id"]})
            selected += 1
            if selected == count:
                break
        require(selected == count, f"Not enough distinct repositories for {family}")
    return {"dataset_sha256": digest(raw), "seed": seed, "fraction": 0.20, "selected": chosen}


def prepare(dataset, corpus_root, previous_path, draw, selection, output, *, profiles=None,
            configuration_only=False):
    old_bytes = previous_path.read_bytes()
    previous = json.loads(old_bytes)
    require(answer_modes(previous) in CONSTRUCTION_MODES, "Previous round must be a construction run")
    if configuration_only:
        require(all(row["family"] == "configuration" for row in draw["selected"]),
                "Configuration-only construction requires configuration cases")
    validate(previous["draft"], previous["draft_request"])
    require(draw["dataset_sha256"] == selection["dataset_sha256"] == digest(dataset.read_bytes()),
            "Selection and draw must use the same dataset")
    require({(r["row"], r["repo"]) for r in draw["selected"]}
            == {(r["row"], r["repo"]) for r in selection["construction"]},
            "Source selection differs from the seeded draw")
    request = make_request(dataset, corpus_root, selection)
    examples = json.loads(request["messages"][1]["content"])["examples"]
    require({(r["question_id"], r["commit"]) for r in examples} ==
            {(f"Q{r['row']:03d}", r["commit"]) for r in draw["selected"]}, "Commit differs from the seeded draw")
    previous_examples = json.loads(previous["draft_request"]["messages"][1]["content"])
    by_id = defaultdict(list)
    for case in [*previous_examples["examples"], *previous_examples.get("prior_evidence", [])]:
        by_id[case["question_id"]].extend(case["excerpts"])
    prior = defaultdict(dict)
    for entry in previous["draft"]["design_evidence"]:
        qid, path = entry["question_id"], entry["path"]
        start, end = entry["start_line"], entry["end_line"]
        window = next(w for w in by_id[qid]
                      if w["path"] == path and w["start_line"] <= start <= end <= w["end_line"])
        lines = window["content"].split("\n")
        offset = window["start_line"]
        prior[qid][(path, start, end)] = {
            "path": path, "start_line": start, "end_line": end,
            "content": "\n".join(lines[start - offset:end - offset + 1]),
        }
    prior_evidence = [{"question_id": qid, "excerpts": list(windows.values())} for qid, windows in prior.items()]
    by_row = {f"Q{r['row']:03d}": r for r in selection["construction"]}
    cases = [{"question_id": case["question_id"], "snapshot": str(
        child(corpus_root, by_row[case["question_id"]]["corpus"]))} for case in examples]
    _, _, response_format = request["messages"][0]["content"].partition("Return a JSON object")
    revision = CONFIGURATION_REVISION if configuration_only else REVISION
    request["messages"][0]["content"] = revision + "\n\nReturn a JSON object" + response_format
    request["messages"][1]["content"] = encoded({
        "examples": examples, "prior_schema": previous["draft"], "prior_evidence": prior_evidence,
        "reviewed_schema_feedback": [],
    }).decode("utf-8")
    request.pop("max_tokens")
    request.update(stream=True, stream_options={"include_usage": True})
    references = {  # Official references are written only to the private scoring file.
        i: json.loads(line) for i, line in enumerate(dataset.read_bytes().splitlines(), 1) if f"Q{i:03d}" in by_row
    }
    refs = [{"local_id": case["question_id"], "repo": case["repo"], "commit_id": case["commit"],
             "question": case["question"], "question_zh": by_row[case["question_id"]]["question_zh"],
             "reference_answer": references[int(case["question_id"][1:])]["answer"]} for case in examples]
    answer_fields = ({"model_config": previous["model_config"]} if profiles is None
                     else answer_config_fields(previous["model_config"], profiles))
    batch = {"previous_manifest_sha256": digest(old_bytes), "draw": draw, "cases": cases,
             "limits": previous["limits"], **answer_fields,
             "schema_template_sha256": digest(encoded(request))}
    if previous.get("hybrid_navigation"):
        require(previous.get("oak_navigation") is True, "Hybrid construction requires entity navigation")
        batch.update(oak_navigation=True, hybrid_navigation=True)
    if configuration_only or (batch.get("hybrid_navigation") and answer_modes(previous) == OAK_ONLY):
        batch["answer_modes"] = list(OAK_ONLY)
        batch.pop("baseline_model_config", None)
    output.mkdir()
    write_new(output / "batch.json", batch)
    write_new(output / "schema-template.json", request)
    write_new(output / "private-references.json", refs)


def with_feedback(prepared, feedback_file, output, profile):
    batch = read_json(prepared / "batch.json")
    wire = (prepared / "schema-template.json").read_bytes()
    require(digest(wire) == batch["schema_template_sha256"], "Schema template changed")
    feedback = read_json(feedback_file)
    require(set(feedback) == {"base_sha256", "schema_feedback"}
            and feedback["base_sha256"] == batch["previous_manifest_sha256"],
            "Review refers to a different construction round")
    comments = feedback["schema_feedback"]
    require(isinstance(comments, list) and all(isinstance(item, str) and item.strip() for item in comments),
            "Schema feedback must be a list of nonempty strings")
    request = json.loads(wire)
    content = json.loads(request["messages"][1]["content"])
    content["reviewed_schema_feedback"] = comments
    request["messages"][1]["content"] = encoded(content).decode("utf-8")
    request["model"] = profile["model"]
    output.mkdir()
    write_new(output / "request.json", request)
    plan = {"role": "schema", "profile": profile, "request_sha256": digest(encoded(request)),
            "max_output_tokens": request.get("max_tokens")}
    write_new(output / "plan.json", plan)
    return digest(encoded(plan))


def prepare_graphs(batch_dir, schema_dir, reasoner_dir, output, profile):
    from hermit_check import require_pass
    from prepare_extraction import prepare as prepare_extraction

    batch = read_json(batch_dir / "batch.json")
    request_wire = (schema_dir / "request.json").read_bytes()
    schema_plan = read_json(schema_dir / "plan.json")
    require(schema_plan["role"] == "schema" and schema_plan["request_sha256"] == digest(request_wire),
            "Schema request differs from its plan")
    template_wire = (batch_dir / "schema-template.json").read_bytes()
    require(digest(template_wire) == batch["schema_template_sha256"], "Schema template changed")
    template_data = json.loads(json.loads(template_wire)["messages"][1]["content"])
    request = json.loads(request_wire)
    request_data = json.loads(request["messages"][1]["content"])
    require(all(template_data[key] == request_data[key] for key in ("examples", "prior_schema", "prior_evidence")),
            "Approved schema request differs from the selected batch")
    draft = read_json(schema_dir / "draft.json")
    validate(draft, request)
    result = require_pass(draft, reasoner_dir)
    by_id = {case["question_id"]: case for case in batch["cases"]}
    examples = request_data["examples"]
    require(len(by_id) == len(examples) and set(by_id) == {e["question_id"] for e in examples},
            "Snapshot list differs from new construction cases")
    candidate = {
        "draft": draft, "draft_request": request, "limits": batch["limits"], "model_config": batch["model_config"],
        "cases": [{**{key: example[key] for key in ("question_id", "repo", "commit", "question")},
                   "snapshot": by_id[example["question_id"]]["snapshot"], "graph_case": example,
                   "chunks": [], "function": None} for example in examples],
    }
    if "baseline_model_config" in batch:
        candidate["baseline_model_config"] = batch["baseline_model_config"]
    if answer_modes(batch) == OAK_ONLY:
        candidate["answer_modes"] = list(OAK_ONLY)
    if batch.get("hybrid_navigation"):
        candidate.update(oak_navigation=True, hybrid_navigation=True)
    output.mkdir()
    path = output / "candidate.json"
    write_new(path, candidate)
    write_new(output / "revision.json", {
        "candidate_sha256": digest(path.read_bytes()), "rebuild_required": sorted(by_id),
        "owl_sha256": result["owl_sha256"],
    })
    plan = prepare_extraction(request, draft, profile, output / "extraction", max_tokens=None, stream=True)
    return digest(encoded(plan))


def assemble(prepared, output, *, approved_sha=None, keys_file=None, fixture_chunks=None, workers=1):
    from kernel import build_graph

    revision = read_json(prepared / "revision.json")
    wire = (prepared / "candidate.json").read_bytes()
    require(digest(wire) == revision["candidate_sha256"], "Graph candidate changed")
    candidate = json.loads(wire)
    plan = read_json(prepared / "extraction" / "plan.json")
    require(plan["schema_sha256"] == digest(encoded(candidate["draft"])), "Graph plan uses a different schema")
    by_id = {case["question_id"]: case for case in candidate["cases"]}
    case_ids = [item["question_id"] for item in plan["requests"]]
    require(len(case_ids) == len(by_id) and set(case_ids) == set(by_id), "Extraction case scope changed")
    for item in plan["requests"]:
        qid = item["question_id"]
        raw = (prepared / "extraction" / f"{qid}.request.json").read_bytes()
        require(digest(raw) == item["request_sha256"], "Extraction request changed")
        request = json.loads(json.loads(raw)["messages"][1]["content"])
        require(request["case"] == by_id[qid]["graph_case"]
                and request["schema"] == {k: candidate["draft"][k] for k in ("entities", "relations")},
                "Extraction request differs from its case or schema")
    if fixture_chunks is None:
        from refinement_cli import extract
        chunks = extract(prepared, approved_sha, keys_file, workers=workers)
    else:
        chunks = fixture_chunks
    require(set(chunks) == set(by_id), "Every selected case must have graph chunks")
    for qid, case in by_id.items():
        graph = build_graph(candidate["draft"], case["graph_case"], chunks[qid])
        require(graph["nodes"] and graph["edges"], f"Empty graph for {qid}")
        case["chunks"] = chunks[qid]
    write_new(output, candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("sample")
    for arg in ("dataset", "pool", "output"):
        draw.add_argument(arg, type=Path)
    draw.add_argument("--seed", type=int, required=True)
    batch = commands.add_parser("prepare")
    for arg in ("dataset", "corpora", "previous", "draw", "selection", "output"):
        batch.add_argument(arg, type=Path)
    batch.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    batch.add_argument("--configuration-only", action="store_true")
    feedback = commands.add_parser("feedback")
    for arg in ("batch", "review", "output"):
        feedback.add_argument(arg, type=Path)
    feedback.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    graphs = commands.add_parser("prepare-graphs")
    for arg in ("batch", "schema", "reasoner", "output"):
        graphs.add_argument(arg, type=Path)
    graphs.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    attach = commands.add_parser("assemble")
    attach.add_argument("prepared", type=Path)
    attach.add_argument("output", type=Path)
    attach.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS)
    attach.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    group = attach.add_mutually_exclusive_group(required=True)
    group.add_argument("--approved-extraction-sha256")
    group.add_argument("--fixture-chunks", type=Path)
    args = parser.parse_args()
    if args.command == "sample":
        write_new(args.output, sample(args.dataset, read_json(args.pool), args.seed))
    elif args.command == "prepare":
        prepare(args.dataset, args.corpora, args.previous, read_json(args.draw), read_json(args.selection),
                args.output, profiles=load_profiles(args.api_config), configuration_only=args.configuration_only)
    elif args.command == "feedback":
        print(with_feedback(args.batch, args.review, args.output, load_profiles(args.api_config)["schema"]))
    elif args.command == "prepare-graphs":
        print(prepare_graphs(args.batch, args.schema, args.reasoner, args.output,
                             load_profiles(args.api_config)["extraction"]))
    else:
        fixtures = read_json(args.fixture_chunks) if args.fixture_chunks else None
        assemble(args.prepared, args.output, approved_sha=args.approved_extraction_sha256,
                 keys_file=args.keys_file, fixture_chunks=fixtures, workers=args.workers)


if __name__ == "__main__":
    main()
