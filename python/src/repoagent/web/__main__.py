"""python -m repoagent.web / repoagent web：基于 graph_v3（含可选 MemP）启动本地问答服务。"""

import argparse
import json
import os
from pathlib import Path

from repoagent.graph_v3.memory import MemoryConfig
from repoagent.models.config import ModelConfigSnapshot
from repoagent.models.factory import load_model_credential
from repoagent.repositories.github import GitHubClient
from repoagent.repositories.sources import load_token
from repoagent.web.lease import DirectoryLease
from repoagent.web.server import create_server
from repoagent.web.service import ChatService


def _parse_repo_spec(item: str) -> tuple[str, Path, str]:
    name, sep, rest = item.partition("=")
    if not sep or not name.strip() or len(name) > 80:
        raise ValueError("Invalid repository alias specification")
    path_text, at_sep, ref = rest.rpartition("@")
    if at_sep and path_text and not Path(rest).exists():
        return name.strip(), Path(path_text), ref or "HEAD"
    return name.strip(), Path(rest), "HEAD"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        action="append",
        default=[],
        metavar="NAME=PATH[@REF]",
        help="Register a local Git repository (auto-prepared and indexed by graph_v3)",
    )
    parser.add_argument(
        "--snapshot",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Register a local Git repository or legacy snapshot directory",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("work/web-graph-v3"))
    parser.add_argument("--graph-data", type=Path, help="Optional graph_v3 index/session storage directory")
    parser.add_argument("--model-dir", type=Path, help="Optional LocalE5 ONNX model directory for repo vectors and MemP fallback")
    parser.add_argument("--memory-model-dir", type=Path, help="Optional local ONNX embedding model directory for MemP vector retrieval only")
    parser.add_argument("--memory-embed-config", type=Path, help="Optional JSON config for an online OpenAI-compatible embedding endpoint for MemP")
    parser.add_argument("--memory-embed-env-file", type=Path, help="Optional local credential file for --memory-embed-config")
    parser.add_argument("--enriched", action="store_true", help="Use enriched graph vector chunks")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mock-script", type=Path)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--capability-cache", type=Path)
    parser.add_argument("--initial-model-source", choices=["live", "mock"])
    parser.add_argument("--usage-ledger", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--github-token-env", metavar="VARIABLE_NAME")
    parser.add_argument("--github-env-file", type=Path)
    parser.add_argument(
        "--memory-mode",
        choices=["off", "script", "trajectory", "proceduralization"],
        default="off",
        help="Optional MemP procedural memory mode for graph_v3 turns",
    )
    parser.add_argument("--memory-scope", choices=["layered", "global", "repo"], default="layered")
    parser.add_argument("--memory-top-k", type=int, default=3)
    parser.add_argument("--memory-min-score", type=float, default=0.18)
    parser.add_argument(
        "--memory-update",
        choices=["off", "stats", "validation", "adjustment"],
        default="off",
    )
    parser.add_argument("--memory-judge", action="store_true")
    parser.add_argument("--memory-llm-keywords", action="store_true")
    parser.add_argument("--memory-db", type=Path)
    parser.add_argument("--memory-model-config", type=Path)
    parser.add_argument("--memory-env-file", type=Path)
    args = parser.parse_args(argv)
    server = None
    lease = None
    try:
        if args.mock_script is None and args.model_config is None:
            raise ValueError("Provide live configuration or mock script")
        snapshots = {}
        for item in args.snapshot:
            name, sep, path = item.partition("=")
            if not sep or not name.strip() or len(name) > 80 or name in snapshots:
                raise ValueError("Invalid or duplicate snapshot alias")
            snapshots[name] = Path(path)
        repos = {}
        for item in args.repo:
            name, path, ref = _parse_repo_spec(item)
            if name in snapshots or name in repos:
                raise ValueError("Duplicate repository alias")
            repos[name] = (path, ref)
        if not 1 <= args.port <= 65535:
            raise ValueError("Invalid port")
        snapshot, responses, keys, key_env = None, None, (), None
        memory_snapshot = None
        if args.mock_script:
            if args.model_config is None and (
                (args.env_file and not args.github_token_env)
            ):
                raise ValueError("Mock mode does not accept live settings")
            raw = args.mock_script.read_bytes()
            if len(raw) > 1024 * 1024:
                raise ValueError("Mock script too large")
            responses = json.loads(raw.decode("utf-8-sig"))
            if not isinstance(responses, list):
                raise ValueError("Mock script must be a list")
        if args.model_config:
            snapshot = ModelConfigSnapshot.load(
                args.model_config, capability_cache=args.capability_cache
            )
            key_env = snapshot.create_config().key_env
            if args.env_file:
                os.environ[key_env] = load_model_credential(key_env, args.env_file)
            keys = (os.environ.get(key_env, ""),)
        if args.memory_model_config:
            memory_snapshot = ModelConfigSnapshot.load(
                args.memory_model_config, capability_cache=args.capability_cache
            )
            mem_key_env = memory_snapshot.create_config().key_env
            mem_env_file = args.memory_env_file or args.env_file
            if mem_env_file:
                os.environ[mem_key_env] = load_model_credential(mem_key_env, mem_env_file)
            mem_secret = os.environ.get(mem_key_env, "")
            if mem_secret:
                keys += (mem_secret,)
        if args.github_env_file and not args.github_token_env:
            raise ValueError("GitHub env file requires explicit selected variable")
        github_token = load_token(
            args.github_token_env,
            env_file=args.github_env_file
            or (args.env_file if args.github_token_env else None),
            model_env=key_env,
        )
        if github_token and github_token in keys:
            raise ValueError("GitHub credential must be separate from model credential")
        if github_token:
            keys += (github_token,)
        # 构造服务会恢复在途状态，必须先确保没有另一服务使用同一数据库。
        output = args.output_dir.resolve()
        all_paths = list(snapshots.values()) + [p for p, _ in repos.values()]
        if any(
            output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output)
            for p in all_paths
        ):
            raise ValueError("Output must be separate from snapshots")
        lease = DirectoryLease(output)
        mem_config = MemoryConfig(
            mode=args.memory_mode,
            scope=args.memory_scope,
            top_k=args.memory_top_k,
            min_score=args.memory_min_score,
            update=args.memory_update,
            use_judge=args.memory_judge,
            use_llm_keywords=args.memory_llm_keywords,
        )
        service = ChatService(
            snapshots,
            args.output_dir,
            repos=repos,
            graph_data_dir=args.graph_data,
            model_dir=args.model_dir,
            memory_model_dir=args.memory_model_dir,
            memory_embed_config=args.memory_embed_config,
            memory_embed_env_file=args.memory_embed_env_file or args.env_file,
            enriched=args.enriched,
            memory_config=mem_config,
            memory_db=args.memory_db,
            memory_model_snapshot=memory_snapshot,
            model_snapshot=snapshot,
            usage_path=args.usage_ledger,
            mock_responses=responses,
            secrets=keys,
            initial_model_source=args.initial_model_source,
            github_client=GitHubClient(token=github_token),
        )
        server = create_server(service, args.port)
        print(
            f"RepoAgent (graph_v3) 本地服务：http://127.0.0.1:{args.port}（Ctrl+C退出）",
            flush=True,
        )
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except Exception:
        print(
            "启动失败：请核对快照、端口、模型v3/密钥与用量记录配置；未输出敏感错误原文。"
        )
        return 2
    finally:
        if server:
            server.server_close()
        if lease:
            lease.close()


if __name__ == "__main__":
    raise SystemExit(main())
