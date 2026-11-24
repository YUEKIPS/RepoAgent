"""Freeze and dispatch a single authorized OaK schema request."""

import argparse
import json
from http.client import HTTPException
from pathlib import Path

from benchmark import encoded, write_new
from model_api import DEFAULT_KEYS, DEFAULT_PROFILES, check_profile, get_key, load_profiles, post_completion
from prepare import digest, read_json
from schema import require, validate


def prepare(request, output, profile, max_tokens=None):
    request = read_json(request)
    profile = check_profile(profile)
    require("messages" in request and request.get("response_format") == {"type": "json_object"},
            "Expected a prepared schema drafting request")
    request["model"] = profile["model"]
    if max_tokens is not None:
        require(1 <= max_tokens <= 65536, "Invalid schema output limit")
        request["max_tokens"] = max_tokens
    output.mkdir()
    write_new(output / "request.json", request)
    plan = {"role": "schema", "profile": profile, "request_sha256": digest(encoded(request)),
            "max_output_tokens": request.get("max_tokens")}
    write_new(output / "plan.json", plan)
    return digest(encoded(plan))


def send(output, approved_sha, keys_file):
    require(digest((output / "plan.json").read_bytes()) == approved_sha, "Approval digest mismatch")
    plan = read_json(output / "plan.json")
    profile = check_profile(plan["profile"])
    request_bytes = (output / "request.json").read_bytes()
    require(plan["role"] == "schema" and digest(request_bytes) == plan["request_sha256"],
            "Schema request differs from approval")
    request = json.loads(request_bytes)
    require(request["model"] == profile["model"] and request.get("max_tokens") == plan["max_output_tokens"],
            "Schema model or budget mismatch")
    key = get_key(profile["key_env"], keys_file)
    write_new(output / "attempt.json", plan)
    try:
        stream_path = output / "schema.sse" if request.get("stream") else None
        raw = post_completion(profile, request_bytes, key, stream_path=stream_path)
    except (OSError, HTTPException, ValueError) as error:
        write_new(output / "status.json", {"state": "unknown", "error_type": type(error).__name__,
                                          "http_status": getattr(error, "code", None)})
        raise SystemExit("Schema request failed; recorded without retry") from None
    with (output / "response.json").open("xb") as file:
        file.write(raw)
    response = json.loads(raw)
    choice = response["choices"][0]
    status = {"state": "received", "finish_reason": choice["finish_reason"],
              "model": response.get("model"), "usage": response.get("usage")}
    write_new(output / "status.json", status)
    if choice["finish_reason"] == "stop":
        draft = json.loads(choice["message"]["content"])
        validate(draft, request)
        write_new(output / "draft.json", draft)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    command = subs.add_parser("prepare")
    command.add_argument("request", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    command.add_argument("--max-output", type=int)
    command = subs.add_parser("send")
    command.add_argument("prepared", type=Path)
    command.add_argument("--approved-plan-sha256", required=True)
    command.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.request, args.output, load_profiles(args.api_config)["schema"], args.max_output))
    else:
        print(send(args.prepared, args.approved_plan_sha256, args.keys_file))


if __name__ == "__main__":
    main()
