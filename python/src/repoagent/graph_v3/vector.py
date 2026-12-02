"""Local E5 embeddings and a version-bound SQLite vector sidecar."""

import hashlib
import json
import os
import sqlite3
import struct
import tempfile
import time
from contextlib import closing
from pathlib import Path

from .index import json_text, metadata, scope_sql
from .source import digest, open_readonly, publish

MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_NAME = "intfloat/multilingual-e5-small"
MODEL_HASHES = {
    "model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}


class VectorError(ValueError):
    pass


class LocalE5:
    dimension = 384
    max_tokens = 512

    def __init__(self, directory):
        self.directory = Path(directory)
        for name, expected in MODEL_HASHES.items():
            with (self.directory / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise VectorError(f"invalid_local_model_file:{name}")
        self.identity = digest(
            MODEL_NAME, MODEL_REVISION, self.max_tokens, "e5-mean-pool-v1"
        )
        self.session = self.tokenizer = None
        self.clipped = 0

    def embed(self, texts, *, query=False):
        if not texts:
            return []
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if self.session is None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.directory / "model.onnx"),
                options,
                providers=["CPUExecutionProvider"],
            )
            self.tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
            self.tokenizer.enable_truncation(max_length=self.max_tokens)
            self.tokenizer.enable_padding(
                pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>"
            )
        prefix = "query: " if query else "passage: "
        encoded = self.tokenizer.encode_batch([prefix + text for text in texts])
        self.clipped += sum(bool(item.overflowing) for item in encoded)
        masks = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": masks,
            "token_type_ids": np.asarray(
                [item.type_ids for item in encoded], dtype=np.int64
            ),
        }
        names = {item.name for item in self.session.get_inputs()}
        hidden = self.session.run(None, {name: inputs[name] for name in names})[0]
        if hidden.ndim != 3 or hidden.shape[-1] != self.dimension:
            raise VectorError("unexpected_embedding_shape")
        summed = (hidden * masks[:, :, None]).sum(axis=1)
        pooled = summed / masks.sum(axis=1, keepdims=True)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(pooled).all() or (norms <= 0).any():
            raise VectorError("invalid_embedding_value")
        return [
            (row / norm).astype("<f4").tobytes() for row, norm in zip(pooled, norms)
        ]


def enable_vectors(db):
    import sqlite_vec

    db.enable_load_extension(True)
    try:
        sqlite_vec.load(db)
    finally:
        db.enable_load_extension(False)


def vector_path(root, index_id, embedder, enriched=False):
    return (
        Path(root)
        / "vectors"
        / f"{digest(index_id, embedder.identity, enriched, 'vec0-v1')}.sqlite3"
    )


def chunk_input(row, enriched):
    if not enriched:
        return row["body"]
    return f"{row['path']}\n{row['qualified'] or ''}\n{row['body']}"


def encode_batch(db, cache, embedder, batch, enriched):
    inputs = [chunk_input(row, enriched) for row in batch]
    keys = [digest(embedder.identity, value) for value in inputs]
    known = {}
    missing = {}
    for key, value in zip(keys, inputs):
        cached = cache.execute(
            "SELECT point FROM embedding WHERE id=?", (key,)
        ).fetchone()
        if cached is None:
            missing[key] = value
        else:
            known[key] = cached[0]
    if missing:
        for key, point in zip(
            missing, embedder.embed(list(missing.values())), strict=True
        ):
            if len(point) != embedder.dimension * 4 or not any(
                struct.unpack(f"<{embedder.dimension}f", point)
            ):
                raise VectorError("invalid_embedding")
            known[key] = point
            cache.execute("INSERT OR IGNORE INTO embedding VALUES(?,?)", (key, point))
        cache.commit()
    for key, row in zip(keys, batch):
        result = db.execute(
            "INSERT INTO item (chunk,path) VALUES(?,?)", (row["id"], row["path"])
        )
        db.execute(
            "INSERT INTO vectors (rowid, embedding) VALUES(?,?)",
            (result.lastrowid, known[key]),
        )
    return len(missing)


def build_vectors(
    root, graph_path, embedder, *, enriched=False, progress=lambda *_: None
):
    started = time.monotonic()
    with closing(open_readonly(graph_path)) as graph:
        graph_meta = metadata(graph)
        identity = graph_meta["index_id"]
        path = vector_path(root, identity, embedder, enriched)
        if path.is_file():
            progress("vectors_ready", identity)
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".building")
        os.close(fd)
        stage = Path(temporary)
        failure_path = path.with_suffix(".failed")
        try:
            with (
                closing(sqlite3.connect(stage)) as db,
                closing(
                    sqlite3.connect(Path(root) / "embedding-cache.sqlite3", timeout=60)
                ) as cache,
                db,
            ):
                enable_vectors(db)
                db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                db.execute(
                    "CREATE TABLE item (rowid INTEGER PRIMARY KEY, chunk TEXT UNIQUE, path TEXT)"
                )
                db.execute("CREATE INDEX item_path ON item(path)")
                db.execute(
                    f"CREATE VIRTUAL TABLE vectors USING vec0(embedding float[{int(embedder.dimension)}] distance_metric=cosine)"
                )
                cache.execute("PRAGMA journal_mode=WAL")
                cache.execute(
                    "CREATE TABLE IF NOT EXISTS embedding (id TEXT PRIMARY KEY, point BLOB)"
                )
                rows = graph.execute(
                    "SELECT chunk.*,node.qualified FROM chunk LEFT JOIN node ON node.id=chunk.symbol ORDER BY chunk.rowid"
                )
                encoded, items = 0, 0
                clipped_before = getattr(embedder, "clipped", 0)
                progress("embedding", identity)
                while batch := rows.fetchmany(16):
                    encoded += encode_batch(db, cache, embedder, batch, enriched)
                    items += len(batch)
                if items != graph_meta["chunks"]:
                    raise VectorError("incomplete_vector_index")
                values = dict(
                    index_id=identity,
                    model=embedder.identity,
                    dimension=embedder.dimension,
                    enriched=enriched,
                    items=items,
                    encoded=encoded,
                    reused=items - encoded,
                    clipped_inputs=getattr(embedder, "clipped", 0) - clipped_before,
                    elapsed_seconds=round(time.monotonic() - started, 6),
                )
                db.executemany(
                    "INSERT INTO meta VALUES(?,?)",
                    ((key, json_text(value)) for key, value in values.items()),
                )
            publish(stage, path)
            failure_path.unlink(missing_ok=True)
        except Exception as error:
            if not path.exists():
                failure_path.write_text(type(error).__name__, encoding="ascii")
            raise
        finally:
            stage.unlink(missing_ok=True)
    progress("vectors_ready", identity)
    return path


class VectorSearch:
    def __init__(self, root, index_id, embedder, enriched=False):
        self.embedder = embedder
        self.index_id = index_id
        self.path = vector_path(root, index_id, embedder, enriched)

    def status(self):
        if self.path.is_file():
            return "ready"
        return "failed" if self.path.with_suffix(".failed").is_file() else "not_ready"

    def search(self, question, scope, limit):
        status = self.status()
        if status != "ready":
            return [], status
        with closing(open_readonly(self.path)) as db:
            enable_vectors(db)
            info = {
                row["key"]: json.loads(row["value"])
                for row in db.execute("SELECT key,value FROM meta")
            }
            if (
                info["index_id"] != self.index_id
                or info["model"] != self.embedder.identity
            ):
                raise VectorError("vector_identity_mismatch")
            encoded = self.embedder.embed([question], query=True)[0]
            if not scope:
                rows = db.execute(
                    """
                    SELECT item.chunk, hit.distance FROM
                    (SELECT rowid, distance FROM vectors WHERE embedding MATCH ? AND k=?) hit
                    JOIN item ON item.rowid=hit.rowid ORDER BY hit.distance, item.chunk
                    """,
                    (encoded, limit),
                )
            else:
                predicate, values = scope_sql("item.path", scope)
                rows = db.execute(
                    f"""
                    SELECT item.chunk, vec_distance_cosine(vectors.embedding, ?) AS distance
                    FROM item JOIN vectors ON item.rowid=vectors.rowid
                    WHERE {predicate} ORDER BY distance, item.chunk LIMIT ?
                    """,
                    (encoded, *values, limit),
                )
            return [row["chunk"] for row in rows], "ready"
