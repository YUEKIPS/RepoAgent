"""Prepare and run independent RepoAgent construction and source-assisted comparisons."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from benchmark import CONSTRUCTION, INTEGRATION_PROMPT, RUN_PRESETS, answer_modes, encoded, use_agentbench, write_new
from compose import verify_catalog
from kernel import build_graph
from model_api import DEFAULT_BASELINE_KEYS, DEFAULT_KEYS, DEFAULT_PROFILES, get_key, load_profiles
from prepare import digest, read_json
from react_adapter import run_oak
from schema import require, validate


BASE_CASE_FIELDS = {"question_id", "repo", "commit", "question", "snapshot"}
GRAPH_CASE_FIELDS = {"graph_case", "chunks", "function"}


def validate_manifest(manifest):
    modes = answer_modes(manifest)
    base_fields = {"cases", "limits", "model_config"}
    graph_fields = {"draft", "draft_request"}
    allowed = base_fields | graph_fields | {
        "function_catalog", "baseline_model_config", "answer_modes", "source_manifest_sha256",
        "oak_first", "oak_navigation", "hybrid_navigation",
    }
    require(base_fields <= manifest.keys() <= allowed, "Unexpected benchmark manifest fields")
    oak_first = manifest.get("oak_first", False)
    require(type(oak_first) is bool, "oak_first must be a boolean")
    require(not oak_first or "oak_with_source" in modes, "oak_first requires source-assisted OaK")
    require(modes != INTEGRATION_PROMPT or oak_first, "Prompt comparison requires oak_first")
    oak_navigation = manifest.get("oak_navigation", False)
    require(type(oak_navigation) is bool, "oak_navigation must be a boolean")
    require(not oak_navigation or modes != ("baseline",), "Entity navigation requires an OaK arm")
    hybrid = manifest.get("hybrid_navigation", False)
    require(type(hybrid) is bool and (not hybrid or (oak_navigation and "function_catalog" in manifest)),
            "Hybrid navigation requires composed navigation tools")
    require(isinstance(manifest["cases"], list) and manifest["cases"], "No questions selected")
    if modes != ("baseline",):
        require(graph_fields <= manifest.keys(), "OaK modes require a schema and its request")
        validate(manifest["draft"], manifest["draft_request"])
    if "source_manifest_sha256" in manifest:
        sha = manifest["source_manifest_sha256"]
        require(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha), "Invalid source manifest digest")
    for case in manifest["cases"]:
        fields = set(case)
        if modes == ("baseline",):
            require(fields in (BASE_CASE_FIELDS, BASE_CASE_FIELDS | GRAPH_CASE_FIELDS), "Unexpected question material")
        else:
            require(fields == BASE_CASE_FIELDS | GRAPH_CASE_FIELDS, "Expected graph material for each question")
    return modes


def prepare_run(wire, preset, output, *, oak_first=False, oak_navigation=None, hybrid_navigation=False):
    manifest = json.loads(wire)
    modes = RUN_PRESETS[preset]
    projected = {**manifest, "answer_modes": list(modes), "source_manifest_sha256": digest(wire)}
    projected.pop("oak_first", None)
    if oak_first or modes == INTEGRATION_PROMPT:
        projected["oak_first"] = True
    projected.pop("oak_navigation", None)
    inherited_hybrid = projected.pop("hybrid_navigation", False)
    if hybrid_navigation or (oak_navigation is None and inherited_hybrid and modes != ("baseline",)):
        projected.update(oak_navigation=True, hybrid_navigation=True)
    elif oak_navigation:
        projected["oak_navigation"] = True
    validate_manifest(projected)
    if modes == ("baseline",):
        for field in ("draft", "draft_request", "function_catalog"):
            projected.pop(field, None)
        projected["cases"] = [{k: v for k, v in case.items() if k in BASE_CASE_FIELDS}
                              for case in manifest["cases"]]
    write_new(output, projected)
    return digest(encoded(projected))


def live_answer_configs(manifest, profiles, keys_file, baseline_keys_file, *, modes=CONSTRUCTION):
    from repoagent.models.config import ModelConfig

    def validated(data, role):
        config = ModelConfig.model_validate(data)
        profile = profiles.get(role)
        require(profile is not None and {key: getattr(config, key) for key in profile} == profile,
                f"The approved manifest does not match the {role} profile")
        return config

    baseline = None
    if "baseline" in modes and "baseline_model_config" in manifest:
        baseline = validated(manifest["baseline_model_config"], "baseline_answer")
        if modes == ("baseline",):
            return {"baseline": (baseline, get_key(baseline.key_env, baseline_keys_file))}

    oak = validated(manifest["model_config"], "answer")
    oak_key = get_key(oak.key_env, keys_file)
    configs = dict.fromkeys(modes, (oak, oak_key))
    if baseline is not None:
        credential_fields = {"key_env", "account_scope"}
        require(baseline.model_dump(exclude=credential_fields) == oak.model_dump(exclude=credential_fields),
                "Both arms must use identical answer settings apart from credential and account scope")
        baseline_key = get_key(baseline.key_env, baseline_keys_file)
        require(baseline_key != oak_key, "The approved split requires distinct baseline and OaK credentials")
        configs["baseline"] = (baseline, baseline_key)
    return configs


def run_cases(cases, output, normalize, handlers, *, workers=1, metadata=None):
    modes = tuple(handlers)
    metadata = metadata or {}
    seen = set()
    entries = []
    by_id = {}
    for case in cases:
        qid = case["question_id"]
        require(re.fullmatch(r"Q[0-9]+", qid) and qid not in seen, "Invalid or duplicate question ID")
        snapshot = Path(case["snapshot"]).resolve(strict=True)
        manifest = read_json(snapshot / "manifest.json")
        require(manifest["commit"] == case["commit"], "Snapshot and question commit differ")
        if modes != ("baseline",):
            graph_case = case["graph_case"]
            require(case["commit"] == graph_case["commit"] and graph_case["repo"] == case["repo"]
                    and graph_case["question_id"] == qid, "Graph and question identity mismatch")
        seen.add(qid)
        by_id[qid] = case
        for round_id in range(1, len(modes) + 1):
            entries.append({"case_id": f"{qid.lower()}-repoagent-r{round_id}",
                            "question_id": qid, "agent": "repoagent", "round": round_id,
                            "question": case["question"], "snapshot": str(snapshot),
                            "corpus": str(snapshot / "content")})
    require(entries, "No questions selected")
    output.mkdir()
    write_new(output / "manifest.json", {"cases": entries, **metadata})

    def run_case(entry):
        directory = output / "cases" / entry["case_id"]
        directory.mkdir(parents=True)
        write_new(directory / "attempt.json", entry)
        arm = handlers[modes[entry["round"] - 1]]
        try:
            result = arm(by_id[entry["question_id"]], Path(entry["snapshot"]))
        except Exception as error:
            # Keep all scheduled candidates, even if an individual attempt raises.
            write_new(directory / "failure.json", {"error_type": type(error).__name__,
                                                  "usage_unknown": True})
            return {**entry, "status": "failed", "answer": None, "native_unknown_usage_units": 1}
        raw = result.model_dump_json()
        with (directory / "stdout.sanitized").open("x", encoding="utf-8") as record:
            record.write(raw)
        row = entry | normalize("repoagent", raw, 0)
        write_new(directory / "result.json", row)
        return row

    if workers == 1:
        rows = [run_case(entry) for entry in entries]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(run_case, entries))
    write_new(output / "summary.final.json", {"results": rows, **metadata})
    write_new(output / "authorization.json", {"closed": True, "active": False})
    return rows


def run_pairs(cases, output, normalize, baseline, oak, *, workers=1):
    return run_cases(cases, output, normalize, {"baseline": baseline, "oak": oak}, workers=workers)


def main():
    from repoagent.execution.agent import run_agent
    from repoagent.execution.contracts import ExecutionPolicy, Query, Workspace
    from repoagent.execution.limits import Limits
    from repoagent.execution.model_session import ModelSession
    from repoagent.execution.usage_store import UsageStore
    from repoagent.models.chat_completions import ChatCompletionsAdapter
    from repoagent.models.mock import ScriptedModel
    from repoagent.repositories.sources import descriptor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--agentbench", type=Path, default=DEFAULT_KEYS.parent.parent)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS)
    parser.add_argument("--baseline-keys-file", type=Path, default=DEFAULT_BASELINE_KEYS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-run", choices=RUN_PRESETS)
    mode.add_argument("--mock-responses", type=Path)
    mode.add_argument("--approved-manifest-sha256")
    parser.add_argument("--oak-first", action="store_true",
                        help="Enable OaK-first tool guidance when preparing a source-assisted run.")
    navigation = parser.add_mutually_exclusive_group()
    navigation.add_argument("--oak-navigation", action="store_true", default=None,
                            help="Expose the ontology and entity listing.")
    navigation.add_argument("--oak-hybrid-navigation", action="store_true",
                            help="Add first-hop availability and recovery to entity navigation.")
    navigation.add_argument("--no-oak-navigation", action="store_false", dest="oak_navigation",
                            help="Override inherited hybrid navigation in the prepared run.")
    args = parser.parse_args()
    if (args.oak_first or args.oak_navigation is not None or args.oak_hybrid_navigation) and not args.prepare_run:
        parser.error("Set navigation and guidance only through --prepare-run")
    raw = args.manifest.read_bytes()
    if args.prepare_run:
        print(prepare_run(raw, args.prepare_run, args.output, oak_first=args.oak_first,
                          oak_navigation=args.oak_navigation, hybrid_navigation=args.oak_hybrid_navigation))
        return
    manifest = json.loads(raw)
    modes = validate_manifest(manifest)
    limits = Limits.model_validate(manifest["limits"])
    if args.mock_responses:
        policy = ExecutionPolicy()
        scripts = read_json(args.mock_responses)

        def model(qid, arm):
            return ScriptedModel(scripts[qid][arm])
    else:
        policy = ExecutionPolicy(native_thinking="high")
        require(digest(raw) == args.approved_manifest_sha256, "Approval digest mismatch")
        answer_configs = live_answer_configs(
            manifest, load_profiles(args.api_config), args.keys_file, args.baseline_keys_file, modes=modes,
        )

        def model(qid, arm):
            config, api_key = answer_configs[arm]
            adapter = ChatCompletionsAdapter(config, api_key=api_key)
            return ModelSession(adapter, UsageStore(args.output / "usage" / f"{qid}-{arm}.sqlite3"))

    def baseline(case, snapshot):
        query = Query(question=case["question"], workspace=Workspace.bind({"oak": descriptor(snapshot)}),
                      policy=policy)
        return run_agent({"oak": snapshot}, query, model(case["question_id"], "baseline"), limits)

    runners = {"baseline": baseline}
    if modes != ("baseline",):
        draft = manifest["draft"]
        graphs = {case["question_id"]: build_graph(draft, case["graph_case"], case["chunks"])
                  for case in manifest["cases"]}
        function = None
        if "function_catalog" in manifest:
            verify_catalog(manifest, graphs)
            function = {"kind": "composed", "functions": manifest["function_catalog"]["functions"]}
        require(function is not None or all(isinstance(case["function"], dict) for case in manifest["cases"]),
                "Attach a validated function catalog before running the new batch")

        def oak(case, snapshot, mode="oak"):
            return run_oak(snapshot, case["question"], model(case["question_id"], mode),
                           limits, graphs[case["question_id"]], draft, function or case["function"],
                           policy=policy, source_tools=mode in INTEGRATION_PROMPT,
                           oak_first=mode == "oak_with_source" and manifest.get("oak_first", False),
                           oak_navigation=manifest.get("oak_navigation", False),
                           hybrid_navigation=manifest.get("hybrid_navigation", False))

        runners.update(oak=oak, oak_with_source=partial(oak, mode="oak_with_source"),
                       oak_with_source_control=partial(oak, mode="oak_with_source_control"))

    use_agentbench(args.agentbench)
    from parallel_results import normalize
    metadata = {"answer_modes": list(modes), "run_manifest_sha256": digest(raw)}
    if manifest.get("oak_first"):
        metadata["oak_first"] = True
    if manifest.get("oak_navigation"):
        metadata["oak_navigation"] = True
    if manifest.get("hybrid_navigation"):
        metadata["hybrid_navigation"] = True
    if "source_manifest_sha256" in manifest:
        metadata["source_manifest_sha256"] = manifest["source_manifest_sha256"]
    rows = run_cases(manifest["cases"], args.output, normalize, {mode: runners[mode] for mode in modes},
                     workers=args.workers, metadata=metadata)
    print(f"{len(rows)} candidates saved; package with AgentBench workflow.py")


if __name__ == "__main__":
    main()
