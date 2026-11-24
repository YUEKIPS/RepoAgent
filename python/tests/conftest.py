"""临时受控Git仓库；不联网、不修改项目仓库或用户Git身份。"""

import subprocess
from pathlib import Path

import pytest

from repoagent.execution.contracts import Query, RepositoryBinding, Workspace
from repoagent.snapshots.repository import build_snapshot


def run_git(repo: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    """在临时repo中执行独立Git参数并返回stdout字节。

    args不经过shell；input_bytes用于写Git对象；单次-c身份/换行/hooks设置不修改用户全局配置。
    """
    result = subprocess.run(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            f"core.hooksPath={repo / '.git' / 'disabled-hooks'}",
            "-c",
            "user.name=RepoAgent Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-C",
            str(repo),
            *args,
        ],
        input=input_bytes,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return result.stdout


def commit_all(repo: Path) -> str:
    """暂存并提交临时repo全部文件，返回完整commit；仅使用夹具身份。"""
    run_git(repo, "add", "--all")
    run_git(repo, "commit", "--quiet", "--message", "Controlled test fixture")
    return run_git(repo, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def repo(tmp_path):
    """用tmp_path创建受控Git仓库并返回目录。

    包含Java样例、辅助文本和策略排除项；显式字节复制保留样例行号，不执行Java。
    """
    root = tmp_path / "source"
    root.mkdir()
    run_git(root, "init", "--quiet")
    (root / "src").mkdir()
    sample = Path(__file__).resolve().parents[2] / "examples/java/OrderService.java"
    (root / "src/OrderService.java").write_bytes(sample.read_bytes())
    (root / "src/Extra.java").write_bytes(
        b"record Point(int x) {}\ninterface Job { void run(); }\n"
    )
    (root / "README.md").write_text(
        "Order creation uses createOrder.\n", encoding="utf-8"
    )
    (root / "application.yml").write_text("server:\n  port: 8080\n", encoding="utf-8")
    (root / "target").mkdir()
    (root / "target/Ignored.java").write_text("class Ignored {}", encoding="utf-8")
    (root / "notes.txt").write_text("Unsupported extension", encoding="utf-8")
    commit_all(root)
    return root


@pytest.fixture
def sdk_case(repo, tmp_path):
    """准备临时快照、问题、规划及答案，返回四元组供真实适配器的离线测试使用。"""
    snapshot = tmp_path / "snapshot"
    m = build_snapshot(repo, snapshot)
    query = Query(question='Locate createOrder', workspace=Workspace.bind({'fixture': RepositoryBinding(snapshot_id=m.snapshot_id, commit=m.commit, source_kind='local_snapshot', repository='fixture')}))
    plan = {"kind": "plan", "plan": {"queries": ["createOrder"], "kind": "symbol"}}
    answer = {
        "kind": "answer",
        "answer": {
            "answer_status": "answered",
            "answer": "createOrder is the entry.",
            "claims": [{"claim_id": "C1", "text": "createOrder is the entry."}],
            "citations": [
                {'evidence_id': 'E1', 'commit': m.commit, 'path': 'src/OrderService.java', 'start_line': 10, 'end_line': 10, 'claim_ids': ['C1'], 'source_kind': 'local_snapshot', 'snapshot_id': m.snapshot_id, 'repo_id': 'fixture'}
            ],
        },
    }
    return snapshot, query, plan, answer
