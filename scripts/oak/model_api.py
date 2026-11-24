"""Role-specific OaK model profiles and local private API keys."""

import argparse
from http.client import IncompleteRead
import json
import os
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from prepare import read_json


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT.parent.parent / "AgentBench" / "private"
LOCAL_PROFILES = PRIVATE / "oak-models.json"
DEFAULT_PROFILES = LOCAL_PROFILES if LOCAL_PROFILES.is_file() else ROOT / "config" / "oak-models.example.json"
DEFAULT_KEYS = PRIVATE / "oak-keys.env"
DEFAULT_BASELINE_KEYS = PRIVATE / "keys.env"
ROLES = ("schema", "extraction", "answer", "judge")
OPTIONAL_ROLES = ("baseline_answer", "composition")


def check_profile(profile):
    if not isinstance(profile, dict) or set(profile) != {"base_url", "model", "key_env"}:
        raise ValueError("Each model profile requires base_url, model and key_env")
    base_url, model, key_env = (profile[name] for name in ("base_url", "model", "key_env"))
    if not isinstance(base_url, str) or re.search(r"[\s\\?#]", base_url):
        raise ValueError("Expected an HTTPS model API base URL")
    url = urlsplit(base_url)
    if url.scheme != "https" or not url.hostname or url.username is not None or url.password is not None:
        raise ValueError("Expected an HTTPS model API base URL without credentials")
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9_./:-]{1,120}", model):
        raise ValueError("Invalid model name")
    if not isinstance(key_env, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]{0,79}", key_env):
        raise ValueError("Invalid credential variable name")
    return {"base_url": base_url.rstrip("/"), "model": model, "key_env": key_env}


def load_profiles(path=DEFAULT_PROFILES):
    profiles = read_json(path)
    allowed = ROLES + OPTIONAL_ROLES
    if not isinstance(profiles, dict) or set(profiles) - set(OPTIONAL_ROLES) != set(ROLES):
        raise ValueError("Expected schema, extraction, answer and judge profiles; baseline_answer and composition are optional")
    checked = {role: check_profile(profiles[role]) for role in allowed if role in profiles}
    credentials = [profile["key_env"] for role, profile in checked.items() if role != "composition"]
    if len(set(credentials)) != len(credentials):
        raise ValueError("Use a separate credential variable for each role")
    if "composition" in checked:
        composition_key = checked["composition"]["key_env"]
        if composition_key in credentials and composition_key != checked["schema"]["key_env"]:
            raise ValueError("Function composition may only share the schema credential")
    return checked


def answer_config_fields(defaults, profiles):
    oak = {**defaults, **profiles["answer"]}
    configs = {"model_config": oak}
    if "baseline_answer" in profiles:
        configs["baseline_model_config"] = {**oak, **profiles["baseline_answer"], "account_scope": "repoagent-baseline"}
    return configs


def read_key(variable, path=DEFAULT_KEYS):
    if variable in os.environ:
        key = os.environ[variable].strip()
    elif path.is_file():
        values = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == variable:
                values.append(value.strip())
        if len(values) > 1:
            raise ValueError(f"Duplicate credential entry: {variable}")
        key = values[0] if values else ""
        if len(key) >= 2 and key[0] == key[-1] and key[0] in "\"'":
            key = key[1:-1]
    else:
        key = ""
    if key and (not key.isascii() or any(ord(char) < 33 or ord(char) > 126 for char in key)):
        raise ValueError(f"Invalid credential format: {variable}")
    return key or None


def get_key(variable, path=DEFAULT_KEYS):
    key = read_key(variable, path)
    if key is None:
        raise ValueError(f"Missing credential: {variable}")
    return key


def read_completion_stream(response, audit):
    """Read a streamed completion and retain the original SSE bytes."""
    chunks, pending = [], []
    result = {"id": None, "model": None, "usage": None}
    finish = None
    for line in response:
        audit.write(line)
        audit.flush()
        if line.startswith(b"data:"):
            pending.append(line[5:].strip())
        elif line.strip() or not pending:
            continue
        else:
            data = b"\n".join(pending)
            pending.clear()
            if data == b"[DONE]":
                if finish is None:
                    raise IncompleteRead(b"")
                result["choices"] = [{"finish_reason": finish, "message": {"content": "".join(chunks)}}]
                return json.dumps(result, ensure_ascii=False).encode("utf-8")
            event = json.loads(data)
            for field in ("id", "model", "usage"):
                if event.get(field) is not None:
                    result[field] = event[field]
            for choice in event.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                content = (choice.get("delta") or {}).get("content")
                if content:
                    chunks.append(content)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    raise IncompleteRead(b"")


def post_completion(profile, payload, key, *, timeout=240, stream_path=None):
    profile = check_profile(profile)

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    transport = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(
        profile["base_url"] + "/chat/completions", data=payload,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                 "Accept": "text/event-stream" if stream_path else "application/json"},
    )
    with transport.open(request, timeout=timeout) as response:
        if stream_path is not None:
            with stream_path.open("xb") as audit:
                return read_completion_stream(response, audit)
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-config", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--keys-file", type=Path, default=DEFAULT_KEYS)
    parser.add_argument("--baseline-keys-file", type=Path, default=DEFAULT_BASELINE_KEYS)
    args = parser.parse_args()
    for role, profile in load_profiles(args.api_config).items():
        key_file = args.baseline_keys_file if role == "baseline_answer" else args.keys_file
        ready = "configured" if read_key(profile["key_env"], key_file) else "missing"
        print(f"{role}: {profile['model']} · {profile['key_env']} · {ready}")


if __name__ == "__main__":
    main()
