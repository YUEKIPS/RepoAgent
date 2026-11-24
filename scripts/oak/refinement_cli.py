"""Prepare, run, review, and freeze an OaK construction-loop iteration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
from pathlib import Path
import re
import subprocess
import sys

from benchmark import CONSTRUCTION_MODES, OAK_ONLY, answer_modes, use_agentbench, write_new
from construction_judging import judge
from model_api import DEFAULT_KEYS, DEFAULT_PROFILES, check_profile, get_key, load_profiles, post_completion
from prepare import digest, read_json
from refinement import apply, prepare_diagnosis, ready, send_diagnosis
from schema import require


def extract(revision, approved_sha, keys_file, *, workers=1):
    root = revision / "extraction"
    wire = (root / "plan.json").read_bytes()
    require(digest(wire) == approved_sha, "Extraction plan approval mismatch")
    plan = json.loads(wire)
    info = read_json(revision / "revision.json")
    require(plan["role"] == "extraction" and {r["question_id"] for r in plan["requests"]}
            == set(info["rebuild_required"]), "Unexpected extraction scope")
    profile = check_profile(plan["profile"])
    pending = []
    rebuilt = {}
    unresolved = []
    for row in plan["requests"]:
        qid = row["question_id"]
        require(re.fullmatch(r"Q[0-9]+", qid), "Invalid case ID")
        request = read_json(root / f"{qid}.request.json")
        require(digest((root / f"{qid}.request.json").read_bytes()) == row["request_sha256"] and
                request["model"] == profile["model"], "Extraction request changed")
        attempt = root / f"{qid}.attempt.json"
        if attempt.exists():
            require(read_json(attempt) == row, "Extraction attempt differs from its plan")
            status_path = root / f"{qid}.status.json"
            if status_path.is_file():
                last = read_json(status_path)
                if last.get("finish_reason") == "stop":
                    response = (root / f"{qid}.response.json").read_bytes()
                    require(last["response_sha256"] == digest(response), "Saved extraction response changed")
                    try:
                        rebuilt[qid] = [json.loads(json.loads(response)["choices"][0]["message"]["content"])]
                    except ValueError:
                        pass
                    else:
                        continue
            unresolved.append(qid)
            continue
        pending.append((qid, row, request))
    key = get_key(profile["key_env"], keys_file) if pending else None
    def send(item):
        qid, row, request = item
        # The plan contains the exact transport and model parameters.
        wire = (root / f"{qid}.request.json").read_bytes()
        require(digest(wire) == row["request_sha256"], "Extraction request changed")
        write_new(root / f"{qid}.attempt.json", row)
        try:
            audit = root / f"{qid}.stream.sse" if request.get("stream") else None
            raw = post_completion(profile, wire, key, timeout=600, stream_path=audit)
        except (OSError, HTTPException, ValueError) as error:
            write_new(root / f"{qid}.status.json", {"state":"unknown","error_type":type(error).__name__})
            return qid, None
        with (root / f"{qid}.response.json").open("xb") as file:
            file.write(raw)
        body = json.loads(raw)
        choice = body["choices"][0]
        write_new(root / f"{qid}.status.json", {"state":"received","finish_reason":choice["finish_reason"],
                                               "usage":body.get("usage"),"response_sha256":digest(raw)})
        if choice["finish_reason"] != "stop":
            return qid, None
        try:
            chunk = json.loads(choice["message"]["content"])
        except ValueError:
            return qid, None
        write_new(root / f"{qid}.chunk.json", chunk)
        return qid, chunk

    if workers == 1 or len(pending) < 2:
        results = [send(item) for item in pending]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as executor:
            results = list(executor.map(send, pending))
    for qid, chunk in results:
        if chunk is None:
            unresolved.append(qid)
        else:
            rebuilt[qid] = [chunk]
    require(not unresolved, "Missing complete extraction: " + ", ".join(unresolved))
    return rebuilt


def retest(args):
    manifest = args.revision / "retest.json"
    sha = digest(manifest.read_bytes())
    require(sha == read_json(args.revision / "validation.json")["retake_sha256"],
            "Validated benchmark manifest changed")
    batch = args.revision / "retest-batch"
    command = [sys.executable, "-B", str(Path(__file__).with_name("paired.py")),
               str(manifest), str(batch), "--agentbench", str(args.agentbench),
               "--api-config", str(args.api_config), "--keys-file", str(args.keys_file)]
    if args.mock_responses:
        require(not args.live_judge, "Mock answers cannot be sent for live scoring")
        command.extend(("--mock-responses", str(args.mock_responses)))
    else:
        require(args.approved_manifest_sha256 == sha, "Retest approval digest mismatch")
        command.extend(("--approved-manifest-sha256", sha))
    if batch.exists():
        require(read_json(batch / "authorization.json")["closed"],
                "Existing retest batch is not closed")
        stamp = read_json(args.revision / "retest-run.json")
        require(stamp == {"manifest_sha256":sha,"simulated":bool(args.mock_responses)},
                "Saved retest has a different manifest or execution mode")
    else:
        write_new(args.revision / "retest-run.json",
                  {"manifest_sha256":sha,"simulated":bool(args.mock_responses)})
        subprocess.run(command, check=True)
    if args.references:
        judge(manifest, args.references, batch, args.revision / "retest-judging",
              args.agentbench, load_profiles(args.api_config)["judge"], send=args.live_judge)


def freeze(revision, review_file, development_report):
    manifest = revision / "retest.json"
    sha = digest(manifest.read_bytes())
    require(sha == read_json(revision / "validation.json")["retake_sha256"],
            "Validated benchmark manifest changed")
    require(read_json(revision / "retest-run.json") == {"manifest_sha256":sha,"simulated":False},
            "Freeze requires a completed real retest")
    modes = answer_modes(read_json(manifest))
    require(modes in CONSTRUCTION_MODES, "Freeze requires a construction run")
    single = modes == OAK_ONLY
    grading = revision / "retest-judging" / ("oak-report.json" if single else "paired-report.json")
    report = read_json(grading)
    case_field = "cases" if single else "pairs"
    require(answer_modes(report) == modes and report[case_field],
            "Freeze requires the construction retest report")
    development = read_json(development_report)
    require(answer_modes(development) == modes and development[case_field]
            and report[case_field].keys().isdisjoint(development[case_field]),
            "Freeze requires a separate development evaluation")
    review = read_json(review_file)
    development_sha = digest(development_report.read_bytes())
    require(review.get("approved") is True and review.get("candidate_sha256") == sha and
            review.get("construction_report_sha256") == digest(grading.read_bytes()) and
            review.get("development_report_sha256") == development_sha,
            "Review does not approve these validation results")
    target = revision / "frozen"
    target.mkdir()
    write_new(target / "manifest.json", read_json(manifest))
    write_new(target / "freeze.json", {"candidate_sha256":sha, "review":review})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agentbench", type=Path, default=DEFAULT_KEYS.parent.parent)
    parser.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("diagnose")
    for name in ("manifest", "batch", "receipt", "package", "output"):
        p.add_argument(name, type=Path)
    p = sub.add_parser("send-diagnosis")
    p.add_argument("output", type=Path)
    p.add_argument("--approved-plan-sha256", required=True)
    p = sub.add_parser("apply")
    for name in ("manifest", "proposal", "output"):
        p.add_argument(name, type=Path)
    p = sub.add_parser("ready")
    p.add_argument("revision", type=Path)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--rebuilt", type=Path, help="Local JSON mapping of question IDs to fixture chunk arrays")
    inputs.add_argument("--approved-extraction-sha256")
    p = sub.add_parser("retest")
    p.add_argument("revision", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock-responses", type=Path)
    mode.add_argument("--approved-manifest-sha256")
    p.add_argument("--references", type=Path)
    p.add_argument("--live-judge", action="store_true")
    p = sub.add_parser("freeze")
    for name in ("revision", "review", "development_report"):
        p.add_argument(name, type=Path)
    args = parser.parse_args()

    match args.command:
        case "diagnose":
            profile = load_profiles(args.api_config)["judge"]
            print(prepare_diagnosis(args.manifest, args.batch, args.receipt, args.package,
                                    use_agentbench(args.agentbench), profile, args.output))
        case "send-diagnosis":
            send_diagnosis(args.output, args.approved_plan_sha256, args.keys_file)
        case "apply":
            apply(args.manifest, read_json(args.proposal), args.output, load_profiles(args.api_config)["extraction"])
        case "ready":
            data = (extract(args.revision, args.approved_extraction_sha256, args.keys_file)
                    if args.approved_extraction_sha256 else read_json(args.rebuilt) if args.rebuilt else None)
            ready(args.revision, data)
            print(digest((args.revision / "retest.json").read_bytes()))
        case "retest":
            require(not args.live_judge or args.references, "Live judging requires private references")
            retest(args)
        case "freeze":
            freeze(args.revision, args.review, args.development_report)


if __name__ == "__main__":
    main()
