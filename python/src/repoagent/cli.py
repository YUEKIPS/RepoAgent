"""统一命令行入口：主链路已由 graph_v3（含可选 MemP 与 Web 本地服务）全面接管。"""

from repoagent.graph_v3.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
