"""Independent CLI for preparing and investigating a fixed repository version."""

import argparse
import asyncio
import json
import sys
from contextlib import closing
from pathlib import Path

from repoagent.models.base import ModelServiceError

from .answer import GraphAnswers
from .index import build, metadata
from .session import InvestigationSession
from .source import open_readonly, prepare
from .tools import Investigation
from .vector import LocalE5, build_vectors


def emit(value, stream=None):
    print(json.dumps(value, ensure_ascii=True, indent=None), file=stream or sys.stdout)


def progress(state, identity):
    emit({"state": state, "identity": identity}, sys.stderr)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--data", type=Path, default=Path(".repoagent-graph-v3"))
    root.add_argument(
        "--model-dir",
        type=Path,
        help="Directory with the pinned local E5 ONNX and tokenizer files",
    )
    root.add_argument(
        "--enriched",
        action="store_true",
        help="Use the path and symbol embedding input variant",
    )
    commands = root.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser(
        "prepare", help="Read a fixed local or public GitHub Git version"
    )
    prepare_cmd.add_argument("repository")
    prepare_cmd.add_argument("--ref", default="HEAD")
    for name in ("build", "status", "tools", "call", "history", "replay", "ask", "citation", "report"):
        command = commands.add_parser(name)
        command.add_argument("snapshot")
        if name in {"build", "status"}:
            command.add_argument("--fixed-window", action="store_true")
        if name == "build":
            command.add_argument("--vectors", action="store_true")
        if name in {"call", "replay", "history", "ask", "citation", "report"}:
            command.add_argument("--session", required=name in {"history", "citation", "report"})
        if name == "call":
            command.add_argument("tool")
            command.add_argument("arguments", help="Tool arguments as a JSON object")
            command.add_argument("--call-id")
        if name == "replay":
            command.add_argument(
                "file",
                type=Path,
                help="JSON Lines requests with name, arguments and optional call_id",
            )
        if name == "ask":
            command.add_argument("question", nargs="?")
            mode = command.add_mutually_exclusive_group(required=True)
            mode.add_argument("--model-config", type=Path, help="Configured live model")
            mode.add_argument("--script", type=Path, help="Offline JSON array of model responses")
            command.add_argument("--env-file", type=Path, help="Local credential file for the selected model")
            command.add_argument(
                "--check", action="store_true",
                help="Check the snapshot, model credentials and local event loop without a model request",
            )
        if name in {"citation", "report"}:
            command.add_argument("--turn", help="Answer turn ID (defaults to the latest turn)")
        if name == "citation":
            command.add_argument("index", type=int, help="Citation index, starts at 1")
        if name == "report":
            command.add_argument("output", type=Path, help="HTML report output path")
    return root


def configured_adapter(command):
    from repoagent.models.config import resolve_config
    from repoagent.models.factory import create_adapter
    from repoagent.models.transport import require_windows_loopback

    adapter = create_adapter(resolve_config(command.model_config), env_file=command.env_file)
    if adapter.config.output.tools != "native":
        raise ValueError("The graph agent requires native model tools")
    require_windows_loopback()
    return adapter


def answer_command(command, session, root, adapter):
    answers = GraphAnswers(session)
    if command.command == "ask":
        if command.script:
            from repoagent.models.mock import ScriptedModel

            responses = json.loads(command.script.read_text(encoding="utf-8-sig"))
            if not isinstance(responses, list):
                raise ValueError("invalid_model_script")
            model = ScriptedModel(responses)
        else:
            from repoagent.execution.model_session import ModelSession
            from repoagent.execution.usage_store import UsageStore

            model = ModelSession(adapter, UsageStore(root / "sessions" / "qa-usage.sqlite3"))
        result = answers.ask(command.question, model)
        emit(result)
        return {"SUCCEEDED": 0, "CANCELLED": 130}.get(result["execution_status"], 2)
    result = answers.turn(command.turn)
    if command.command == "citation":
        emit(answers.preview(result["turn_id"], command.index - 1))
    else:
        from .report import render_report

        report = render_report(answers, result)
        with command.output.open("x", encoding="utf-8") as output:
            output.write(report)
        emit({"turn_id": result["turn_id"], "report": str(command.output.resolve())})
    return 0


def main(argv=None):
    argument_parser = parser()
    command = argument_parser.parse_args(argv)
    if command.command == "ask":
        if command.script and (command.env_file or command.check):
            argument_parser.error("--env-file and --check require --model-config")
        if not command.check and (not command.question or not command.question.strip()):
            argument_parser.error("ask requires a question unless --check is selected")
    root = command.data.resolve()
    try:
        adapter = (
            configured_adapter(command)
            if command.command == "ask" and command.model_config
            else None
        )
        if command.command == "ask" and command.check:
            with asyncio.Runner() as runner:
                runner.get_loop()
            with closing(Investigation(root, command.snapshot)) as inv:
                emit(inv.describe() | {
                    "state": "local_preflight_passed",
                    "model": adapter.model_id,
                    "model_requests": 0,
                })
            return 0
        if command.command == "prepare":
            snapshot = prepare(root, command.repository, command.ref, progress=progress)
            with closing(Investigation(root, snapshot)) as inv:
                emit(inv.describe() | {"source": inv.source, "state": "catalog_ready"})
            return 0
        model = LocalE5(command.model_dir) if command.model_dir else None
        if command.command == "build":
            if command.vectors and model is None:
                raise ValueError("--vectors requires --model-dir")
            location = build(
                root, command.snapshot, fixed=command.fixed_window, progress=progress
            )
            with closing(open_readonly(location)) as db:
                result = metadata(db)
            if command.vectors:
                vec = build_vectors(
                    root, location, model, enriched=command.enriched, progress=progress
                )
                with closing(open_readonly(vec)) as db:
                    result["vectors"] = metadata(db)
            emit(result)
            return 0
        with closing(
            Investigation(
                root,
                command.snapshot,
                fixed=getattr(command, "fixed_window", False),
                embedder=model,
                enriched=command.enriched,
            )
        ) as inv:
            if command.command == "status":
                states = dict(
                    inv.src.execute("SELECT state, count(*) FROM file GROUP BY state")
                )
                graph = metadata(inv.graph) if inv.graph else None
                emit(
                    inv.describe()
                    | {
                        "source": inv.source,
                        "files": states,
                        "graph": graph,
                        "graph_coverage": inv.coverage(),
                        "vector_state": inv.vector.status()
                        if inv.vector
                        else "disabled",
                    }
                )
                return 0
            with closing(
                InvestigationSession(root, inv, getattr(command, "session", None))
            ) as session:
                if command.command == "tools":
                    emit(
                        {
                            "tools": session.registry.schemas(),
                            "fingerprint": session.registry.fingerprint,
                        }
                    )
                    return 0
                if command.command == "history":
                    emit({"session_id": session.id, "events": session.history()})
                    return 0
                if command.command == "call":
                    result = session.call(
                        command.tool, json.loads(command.arguments), command.call_id
                    )
                    emit({"session_id": session.id, **result})
                    return 0 if result["ok"] else 2
                if command.command in {"ask", "citation", "report"}:
                    return answer_command(command, session, root, adapter)
                ok = True
                with command.file.open(encoding="utf-8-sig") as replay:
                    for line in replay:
                        if not line.strip():
                            continue
                        request = json.loads(line)
                        result = session.call(
                            request["name"],
                            request.get("arguments", {}),
                            request.get("call_id"),
                        )
                        emit({"session_id": session.id, **result})
                        ok = ok and result["ok"]
                return 0 if ok else 2
    except KeyboardInterrupt:
        emit({"error": "cancelled"}, sys.stderr)
        return 130
    except ModelServiceError as error:
        emit({"error": error.code, "message": str(error)}, sys.stderr)
        return 2
    except Exception as error:
        emit({"error": type(error).__name__, "message": str(error)}, sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
