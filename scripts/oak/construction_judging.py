"""Package a closed RepoAgent experiment and execute its authorized blind judging."""

import argparse
import json
from pathlib import Path
import zipfile

from benchmark import (OAK_ONLY, answer_modes, collect_grades, compare_pairs, prepare_grading,
                       send_once, summarize_oak, use_agentbench, validate_batch, write_new)
from model_api import DEFAULT_KEYS, DEFAULT_PROFILES, load_profiles
from prepare import digest
from schema import require


def judge(manifest, references, batch, output, agentbench, profile, *, send=False):
    workflow = use_agentbench(agentbench)
    wire = manifest.read_bytes()
    data = json.loads(wire)
    modes = answer_modes(data)
    rows = validate_batch(batch, data, digest(wire))
    cases = {case["question_id"]: case for case in data["cases"]}
    output.mkdir()
    workflow.build_package(batch, references, output / "export")
    package = output / "export" / "judge-package.zip"
    scope = {qid: {e["path"] for e in case.get("graph_case", {}).get("excerpts", [])}
             for qid, case in cases.items()}
    with zipfile.ZipFile(package) as z:
        visible = json.loads(z.read("package.json"))["answers"]
        for item in visible:
            qid, aid = item["question_id"], item["answer_id"]
            path = f"questions/{qid}/{aid.rsplit('-', 1)[1]}.json"
            candidate = json.loads(z.read(path))
            scope[qid].update(cite["path"] for cite in (candidate.get("citations") or []))
    scope = {qid: sorted(paths) for qid, paths in scope.items()}
    write_new(output / "source-scope.json", scope)
    prepared = output / "requests"
    plan = prepare_grading(workflow, package, scope, prepared, profile=profile, max_output=None, stream=True)
    require(plan["request_count"] == len(rows), "Judge count differs from answer count")
    plan_sha = digest((prepared / "plan.json").read_bytes())
    print(f"Verified anonymous package and {plan['request_count']} judge requests: {plan_sha}", flush=True)
    if not send:
        return
    statuses = send_once(prepared, plan_sha, workers=8, timeout=600)
    if any(item["status"] != "received" for item in statuses):
        print("Some judge requests failed. Their records are preserved; no automatic retries.", flush=True)
        return
    receipt = output / "grades"
    result = collect_grades(workflow, package, prepared, receipt)
    if len(modes) == 2:
        compare_pairs(workflow, receipt / "agentbench-receipt", output / "paired-report.json")
    elif modes == OAK_ONLY:
        summarize_oak(workflow, receipt / "agentbench-receipt", output / "oak-report.json")
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--agentbench", type=Path, default=DEFAULT_KEYS.parent.parent)
    parser.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--authorized-live-judge", action="store_true")
    args = parser.parse_args()
    profile = load_profiles(args.api_config)["judge"]
    if args.authorized_live_judge:
        require(profile == {"base_url": "https://api.deepseek.com", "model": "deepseek-flash",
                            "key_env": "EVAL_OAK_JUDGE_API_KEY"}, "Unexpected paid judge profile")
    judge(args.manifest, args.references, args.batch, args.output, args.agentbench,
          profile, send=args.authorized_live_judge)


if __name__ == "__main__":
    main()
