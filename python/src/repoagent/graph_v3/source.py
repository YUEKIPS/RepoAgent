"""Prepare an immutable Git source view without checking out or running code."""

import hashlib
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

from repoagent.repositories.github import GitHubError, repository_name
from repoagent.repositories.text import DECODER_VERSION, decode_text
from repoagent.snapshots.languages import language_for
from repoagent.snapshots.repository import safe_relative
from repoagent.snapshots.symbols import MAX_FILE_BYTES

COMMIT = re.compile(r"[a-f0-9]{40}|[a-f0-9]{64}")
REMOTE_LIMIT = 256 * 1024 * 1024
SOURCE_LIMIT = 256 * 1024 * 1024
CACHE_LIMIT = 512 * 1024 * 1024
SOURCE_SCHEMA = """
CREATE TABLE source (id TEXT PRIMARY KEY, repository TEXT, commit_id TEXT,
    decoder TEXT, received_bytes INTEGER, elapsed_seconds REAL);
CREATE TABLE file (path TEXT PRIMARY KEY, mode TEXT, blob TEXT, size INTEGER,
    language TEXT, state TEXT, encoding TEXT);
CREATE TABLE payload (blob TEXT PRIMARY KEY, raw BLOB, utf8 BLOB);
"""


class SourceError(ValueError):
    pass


def digest(*parts):
    return hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()


def open_readonly(path):
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def publish(stage, target):
    try:
        if os.name == "nt":
            stage.rename(target.resolve())
        else:
            os.link(stage, target)
    except FileExistsError:
        pass  # A concurrent writer already published this immutable identity.


def git_env():
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("GIT_")
    }
    env.update(
        GIT_TERMINAL_PROMPT="0",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_OPTIONAL_LOCKS="0",
    )
    return env


def git_args(repo, *args):
    return [
        "git",
        "-c",
        "credential.helper=",
        "-c",
        "http.followRedirects=false",
        "-c",
        "protocol.ext.allow=never",
        "-C",
        str(repo),
        *args,
    ]


def git(repo, *args, timeout=30, data=None):
    try:
        result = subprocess.run(
            git_args(repo, *args),
            input=data,
            capture_output=True,
            timeout=timeout,
            env=git_env(),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SourceError(f"git_{args[0]}_unavailable") from error
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise SourceError(
            f"git_{args[0]}_failed: {detail[-1][:300] if detail else result.returncode}"
        )
    return result.stdout


def local_commit(repo, ref):
    commit = (
        git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
        .decode()
        .strip()
    )
    if not COMMIT.fullmatch(commit):
        raise SourceError("invalid_commit")
    return commit


def remote_commit(cache, url, ref):
    if COMMIT.fullmatch(ref):
        return ref
    if ref == "HEAD":
        wanted = ["HEAD"]
    elif ref.startswith(("refs/heads/", "refs/tags/")):
        wanted = [ref]
    else:
        wanted = [f"refs/heads/{ref}", f"refs/tags/{ref}"]
    for name in wanted:
        if name != "HEAD":
            git(cache, "check-ref-format", name)
    patterns = wanted + [
        f"{name}^{{}}" for name in wanted if name.startswith("refs/tags/")
    ]
    rows = (
        git(cache, "ls-remote", "--exit-code", "--", url, *patterns)
        .decode()
        .splitlines()
    )
    values = {name: commit for commit, name in (row.split("\t", 1) for row in rows)}
    found = [
        values.get(f"{name}^{{}}", values[name]) for name in wanted if name in values
    ]
    if len(found) != 1 or not COMMIT.fullmatch(found[0]):
        raise SourceError("ambiguous_or_invalid_remote_ref")
    return found[0]


def directory_size(path):
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except FileNotFoundError:
            continue
    return total


def download(cache, url, commit, *, timeout, limit):
    start = time.monotonic()
    with tempfile.TemporaryFile() as stderr:
        args = git_args(
            cache,
            "-c",
            "protocol.allow=never",
            "-c",
            "protocol.https.allow=always",
            "fetch",
            "--depth=1",
            "--no-tags",
            "--no-recurse-submodules",
            "--",
            url,
            f"{commit}:refs/repoagent/{commit}",
        )
        group = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        with subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            env=git_env(),
            **group,
        ) as process:
            try:
                while process.poll() is None:
                    if time.monotonic() - start > timeout:
                        raise SourceError("git_fetch_timeout")
                    if directory_size(cache / "objects") > limit:
                        raise SourceError("git_fetch_cache_limit")
                    time.sleep(0.1)
            finally:
                if process.poll() is None:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            capture_output=True,
                            timeout=10,
                        )
                        if process.poll() is None:
                            process.kill()
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        if process.returncode:
            stderr.seek(0)
            message = stderr.read(2048).decode("utf-8", "replace").strip().splitlines()
            raise SourceError(
                f"git_fetch_failed: {message[-1] if message else process.returncode}"
            )
    size = directory_size(cache / "objects")
    if size > limit:
        raise SourceError("git_fetch_cache_limit")
    if local_commit(cache, f"refs/repoagent/{commit}") != commit:
        raise SourceError("git_fetch_commit_mismatch")
    return size


def catalog(repo, commit):
    data = git(repo, "ls-tree", "-r", "-l", "-z", "--full-tree", commit)
    for item in data.split(b"\0"):
        if not item:
            continue
        metadata, name = item.split(b"\t", 1)
        mode, _, blob, length = metadata.decode("ascii").split()
        try:
            path = safe_relative(name.decode("utf-8"))
        except (UnicodeError, ValueError):
            path = name.decode("utf-8", "backslashreplace")
            state = "unsupported_path"
        else:
            state = {"160000": "submodule", "120000": "symlink"}.get(mode, "pending")
        size = int(length) if length != "-" else 0
        if state == "pending" and size > MAX_FILE_BYTES:
            state = "oversize"
        yield path, mode, blob, size, language_for(path), state


def batches(rows, limit=4 * 1024 * 1024):
    batch, total = [], 0
    for row in rows:
        if batch and total + row[3] > limit:
            yield batch
            batch, total = [], 0
        batch.append(row)
        total += row[3]
    if batch:
        yield batch


def blobs(repo, rows):
    ids = list(dict.fromkeys(row[2] for row in rows if row[5] == "pending"))
    if not ids:
        return {}
    raw = git(repo, "cat-file", "--batch", data=("\n".join(ids) + "\n").encode())
    cursor, result = 0, {}
    for blob in ids:
        stop = raw.find(b"\n", cursor)
        header = raw[cursor:stop].decode("ascii").split()
        if stop < 0 or len(header) != 3 or header[:2] != [blob, "blob"]:
            raise SourceError("invalid_batch_blob")
        size = int(header[2])
        last = stop + 1 + size
        if raw[last : last + 1] != b"\n":
            raise SourceError("truncated_batch_blob")
        blob_raw = raw[stop + 1 : last]
        oid = hashlib.new(
            "sha1" if len(blob) == 40 else "sha256",
            f"blob {size}\0".encode() + blob_raw,
        ).hexdigest()
        if oid != blob:
            raise SourceError("invalid_blob_hash")
        result[blob] = blob_raw
        cursor = last + 1
    return result


def source_path(root, snapshot):
    if not re.fullmatch(r"[a-f0-9]{64}", snapshot):
        raise SourceError("invalid_snapshot_id")
    return Path(root) / "sources" / f"{snapshot}.sqlite3"


@contextmanager
def cache_guard(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (
        closing(sqlite3.connect(root / "git-cache-lock.sqlite3", timeout=130)) as guard,
        guard,
    ):
        guard.execute("BEGIN IMMEDIATE")
        yield root


def reclaim_git(root, limit=CACHE_LIMIT):
    git_root = (root / "git").resolve()
    if not git_root.is_dir():
        return 0
    caches = sorted(
        (
            path
            for path in git_root.iterdir()
            if path.is_dir()
            and not path.is_symlink()
            and re.fullmatch(r"[a-f0-9]{64}", path.name)
        ),
        key=lambda path: path.stat().st_mtime,
    )
    sizes = [(path, directory_size(path)) for path in caches]
    total, reclaimed = sum(size for _, size in sizes), 0
    for path, size in sizes:
        if total <= limit:
            break
        target = path.resolve()
        if target.parent != git_root:
            continue
        shutil.rmtree(target)
        total -= size
        reclaimed += size
    return reclaimed


def prepare(
    root,
    repository,
    ref="HEAD",
    *,
    progress=lambda *_: None,
    timeout=120,
    remote_limit=REMOTE_LIMIT,
    source_limit=SOURCE_LIMIT,
):
    if "://" not in str(repository):
        return prepare_source(
            root, repository, ref, progress, timeout, remote_limit, source_limit
        )
    with cache_guard(root) as storage:
        try:
            return prepare_source(
                storage, repository, ref, progress, timeout, remote_limit, source_limit
            )
        finally:
            # Published source views copy the selected blobs. Bare Git caches
            # can be reclaimed without losing any candidate session's input.
            reclaim_git(storage)


def prepare_source(
    root, repository, ref, progress, timeout, remote_limit, source_limit
):
    if not ref or len(ref) > 512 or any(ord(char) < 32 for char in ref):
        raise SourceError("invalid_ref")
    root = Path(root).resolve()
    remote = "://" in str(repository)
    started = time.monotonic()
    fetched = 0
    if remote:
        name = repository_name(str(repository))
        identity = f"https://github.com/{name.lower()}"
        url = f"https://github.com/{name}.git"
        cache = root / "git" / digest(identity)
        cache.mkdir(parents=True, exist_ok=True)
        if not (cache / "HEAD").exists():
            git(cache, "init", "--bare", "--quiet")
        commit = remote_commit(cache, url, ref)
        repo = cache
    else:
        repo = Path(repository).resolve(strict=True)
        identity = str(repo)
        commit = local_commit(repo, ref)
    default = (identity, commit, DECODER_VERSION)
    snapshot = digest(
        *(default if source_limit == SOURCE_LIMIT else (*default, source_limit))
    )
    target = source_path(root, snapshot)
    if target.is_file():
        progress("catalog_ready", snapshot)
        return snapshot
    if remote:
        progress("fetching", commit)
        try:
            cached = local_commit(repo, f"refs/repoagent/{commit}")
        except SourceError:
            cached = None
        if cached != commit:
            before = directory_size(repo / "objects")
            after = download(repo, url, commit, timeout=timeout, limit=remote_limit)
            fetched = max(after - before, 0)
        os.utime(repo, None)
    progress("reading_catalog", commit)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=target.parent, suffix=".building")
    os.close(fd)
    stage = Path(name)
    try:
        with closing(sqlite3.connect(stage)) as db, db:
            db.executescript(SOURCE_SCHEMA)
            selected, remaining = [], source_limit
            for path, mode, blob, size, language, state in catalog(repo, commit):
                if state == "pending":
                    if size > remaining:
                        state = "source_budget"
                    else:
                        remaining -= size
                selected.append((path, mode, blob, size, language, state))
            for batch in batches(selected):
                contents = blobs(repo, batch)
                for path, mode, blob, size, language, state in batch:
                    encoding = None
                    if state == "pending":
                        raw = contents[blob]
                        if raw.startswith(
                            b"version https://git-lfs.github.com/spec/v1\n"
                        ):
                            state = "lfs_pointer"
                        else:
                            try:
                                decoded = decode_text(raw)
                            except GitHubError as error:
                                state = error.code
                            else:
                                state, encoding = "readable", decoded.encoding
                                utf8 = decoded.utf8.replace(b"\r\n", b"\n").replace(
                                    b"\r", b"\n"
                                )
                                db.execute(
                                    "INSERT OR IGNORE INTO payload VALUES(?,?,?)",
                                    (blob, raw, utf8),
                                )
                    db.execute(
                        "INSERT OR IGNORE INTO file VALUES(?,?,?,?,?,?,?)",
                        (path, mode, blob, size, language, state, encoding),
                    )
            db.execute(
                "INSERT INTO source VALUES(?,?,?,?,?,?)",
                (
                    snapshot,
                    identity,
                    commit,
                    DECODER_VERSION,
                    fetched,
                    round(time.monotonic() - started, 6),
                ),
            )
        publish(stage, target)
    finally:
        stage.unlink(missing_ok=True)
    progress("catalog_ready", snapshot)
    return snapshot


def file_scope(path, scope):
    return not scope or path == scope or path.startswith(scope + "/")
