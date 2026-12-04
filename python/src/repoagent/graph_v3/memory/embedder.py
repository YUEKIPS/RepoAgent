"""Pluggable local ONNX and OpenAI-compatible remote embedders for MemP retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from repoagent.graph_v3.source import digest
from repoagent.graph_v3.vector import MODEL_HASHES, LocalE5, VectorError


class MemoryEmbedder(Protocol):
    identity: str
    dimension: int | None

    def embed(self, texts: list[str], *, query: bool = False) -> list[bytes]: ...


def _pack_normalized_vector(values: list[float]) -> bytes:
    if not values:
        raise VectorError("empty_embedding_vector")
    norm_sq = 0.0
    for val in values:
        if not math.isfinite(val):
            raise VectorError("invalid_embedding_value")
        norm_sq += val * val
    norm = math.sqrt(norm_sq)
    if norm <= 0.0 or not math.isfinite(norm):
        raise VectorError("invalid_embedding_value")
    return struct.pack(f"<{len(values)}f", *(val / norm for val in values))


def _file_fingerprint(path: Path) -> str:
    """Fast deterministic fingerprint (size + head/tail SHA256) for large ONNX files."""
    size = path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(str(size).encode("ascii"))
    with path.open("rb") as handle:
        head = handle.read(1024 * 1024)
        hasher.update(head)
        if size > 1024 * 1024:
            handle.seek(max(0, size - 1024 * 1024))
            hasher.update(handle.read(1024 * 1024))
    return hasher.hexdigest()[:32]


class LocalOnnxEmbedderConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_name: str = ""
    onnx_file: str = "model.onnx"
    pooling: Literal["mean", "cls", "last_token"] = "mean"
    dimension: int | None = None
    max_tokens: int = Field(default=512, ge=16, le=8192)
    append_eos: bool = False
    pad_token_id: int | None = None
    eos_token_id: int | None = None
    query_prefix: str = ""
    passage_prefix: str = ""


class LocalOnnxEmbedder:
    """Generic local CPU ONNX embedding runner (Qwen3-Embedding, BGE, Nomic, E5, etc.)."""

    def __init__(self, directory: Path | str):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise VectorError(f"missing_local_model_dir:{self.directory}")
        self.config = self._load_config()
        self.onnx_path = self._resolve_onnx_path()
        self.tokenizer_path = self.directory / "tokenizer.json"
        if not self.tokenizer_path.is_file():
            raise VectorError(f"missing_tokenizer_file:{self.tokenizer_path}")
        self.dimension: int | None = self.config.dimension
        self.max_tokens = self.config.max_tokens
        self.identity = digest(
            "local-onnx-embed-v1",
            self.config.model_name or self.directory.name,
            _file_fingerprint(self.onnx_path),
            self.config.pooling,
            self.config.query_prefix,
            self.config.passage_prefix,
            self.config.max_tokens,
            self.config.append_eos,
        )
        self.session = None
        self.tokenizer = None

    def _load_config(self) -> LocalOnnxEmbedderConfig:
        embedder_json = self.directory / "embedder.json"
        if embedder_json.is_file():
            return LocalOnnxEmbedderConfig.model_validate_json(
                embedder_json.read_text(encoding="utf-8-sig")
            )
        hf_cfg_path = self.directory / "config.json"
        hf_cfg = (
            json.loads(hf_cfg_path.read_text(encoding="utf-8-sig"))
            if hf_cfg_path.is_file()
            else {}
        )
        model_type = str(hf_cfg.get("model_type") or "").lower()
        name_hint = (self.directory.name + " " + str(hf_cfg.get("_name_or_path") or "")).lower()
        hidden_size = hf_cfg.get("hidden_size")
        dim = int(hidden_size) if isinstance(hidden_size, int) and hidden_size > 0 else None

        if "qwen3" in model_type or "qwen3-embedding" in name_hint:
            eos_id = hf_cfg.get("eos_token_id")
            if isinstance(eos_id, list) and eos_id:
                eos_id = eos_id[0]
            pad_id = hf_cfg.get("pad_token_id")
            if pad_id is None:
                pad_id = eos_id
            return LocalOnnxEmbedderConfig(
                model_name=self.directory.name,
                pooling="last_token",
                dimension=dim,
                append_eos=True,
                pad_token_id=int(pad_id) if isinstance(pad_id, int) else None,
                eos_token_id=int(eos_id) if isinstance(eos_id, int) else None,
                query_prefix=(
                    "Instruct: Given a code repository Q&A task, retrieve relevant procedural memory strategies\nQuery: "
                ),
                passage_prefix="",
            )
        if "bge" in name_hint:
            return LocalOnnxEmbedderConfig(
                model_name=self.directory.name,
                pooling="cls",
                dimension=dim,
                query_prefix="Represent this sentence for searching relevant passages: ",
                passage_prefix="",
            )
        if "nomic" in name_hint:
            return LocalOnnxEmbedderConfig(
                model_name=self.directory.name,
                pooling="mean",
                dimension=dim,
                query_prefix="search_query: ",
                passage_prefix="search_document: ",
            )
        if "e5" in name_hint:
            return LocalOnnxEmbedderConfig(
                model_name=self.directory.name,
                pooling="mean",
                dimension=dim,
                query_prefix="query: ",
                passage_prefix="passage: ",
            )
        return LocalOnnxEmbedderConfig(
            model_name=self.directory.name,
            pooling="mean",
            dimension=dim,
        )

    def _resolve_onnx_path(self) -> Path:
        candidates = [
            self.directory / self.config.onnx_file,
            self.directory / "model.onnx",
            self.directory / "onnx" / "model.onnx",
            self.directory / "onnx" / "model_int8.onnx",
            self.directory / "onnx" / "model_quantized.onnx",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise VectorError(f"missing_local_onnx_file:{self.directory}")

    def _ensure_loaded(self) -> None:
        if self.session is not None and self.tokenizer is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        max_len = self.max_tokens - (1 if self.config.append_eos else 0)
        self.tokenizer.enable_truncation(max_length=max(16, max_len))
        pad_id = self.config.pad_token_id
        if pad_id is None:
            for candidate in ("<pad>", "[PAD]", "<|endoftext|>", "</s>"):
                found = self.tokenizer.token_to_id(candidate)
                if found is not None:
                    pad_id = found
                    break
        pad_id = int(pad_id or 0)
        self.tokenizer.enable_padding(pad_id=pad_id)

    def embed(self, texts: list[str], *, query: bool = False) -> list[bytes]:
        if not texts:
            return []
        import numpy as np

        self._ensure_loaded()
        prefix = self.config.query_prefix if query else self.config.passage_prefix
        prepared = [prefix + text for text in texts]
        encoded = self.tokenizer.encode_batch(prepared)

        ids_rows: list[list[int]] = []
        mask_rows: list[list[int]] = []
        type_rows: list[list[int]] = []
        eos_id = self.config.eos_token_id
        pad_id = self.config.pad_token_id if self.config.pad_token_id is not None else 0

        if self.config.append_eos and eos_id is not None:
            raw_ids = []
            for item in encoded:
                seq = [tok for tok, m in zip(item.ids, item.attention_mask) if m]
                if not seq or seq[-1] != eos_id:
                    seq.append(eos_id)
                raw_ids.append(seq)
            max_len = max(len(seq) for seq in raw_ids)
            for seq in raw_ids:
                pad_count = max_len - len(seq)
                ids_rows.append(seq + [pad_id] * pad_count)
                mask_rows.append([1] * len(seq) + [0] * pad_count)
                type_rows.append([0] * max_len)
        else:
            for item in encoded:
                ids_rows.append(list(item.ids))
                mask_rows.append(list(item.attention_mask))
                type_rows.append(list(item.type_ids))

        input_ids = np.asarray(ids_rows, dtype=np.int64)
        attention_mask = np.asarray(mask_rows, dtype=np.int64)
        token_type_ids = np.asarray(type_rows, dtype=np.int64)
        batch_size, seq_len = input_ids.shape
        position_ids = np.broadcast_to(
            np.arange(seq_len, dtype=np.int64)[None, :], (batch_size, seq_len)
        ).copy()

        feeds: dict[str, np.ndarray] = {}
        for inp in self.session.get_inputs():
            name = inp.name
            if name == "input_ids":
                feeds[name] = input_ids
            elif name == "attention_mask":
                feeds[name] = attention_mask
            elif name == "token_type_ids":
                feeds[name] = token_type_ids
            elif name == "position_ids":
                feeds[name] = position_ids
            elif name.startswith("past_key_values."):
                # Provide empty KV cache tensor for decoder-backbone ONNX exports (e.g. Qwen3-Embedding).
                shape = []
                for dim_spec in inp.shape:
                    if isinstance(dim_spec, int):
                        shape.append(dim_spec)
                    elif str(dim_spec) == "batch_size":
                        shape.append(batch_size)
                    else:
                        shape.append(0)
                dtype = np.float16 if "float16" in str(inp.type) else np.float32
                feeds[name] = np.zeros(tuple(shape), dtype=dtype)

        output_names = [out.name for out in self.session.get_outputs()]
        target_out = (
            "sentence_embedding"
            if "sentence_embedding" in output_names
            else "last_hidden_state"
            if "last_hidden_state" in output_names
            else output_names[0]
        )
        raw_out = self.session.run([target_out], feeds)[0]

        if raw_out.ndim == 2:
            pooled = raw_out.astype(np.float32)
        elif raw_out.ndim == 3:
            hidden = raw_out.astype(np.float32)
            if self.config.pooling == "cls":
                pooled = hidden[:, 0, :]
            elif self.config.pooling == "last_token":
                last_idx = np.maximum(attention_mask.sum(axis=1) - 1, 0)
                pooled = hidden[np.arange(batch_size), last_idx, :]
            else:
                denom = np.maximum(attention_mask.sum(axis=1, keepdims=True), 1)
                pooled = (hidden * attention_mask[:, :, None]).sum(axis=1) / denom
        else:
            raise VectorError("unexpected_embedding_shape")

        if self.dimension is None:
            self.dimension = int(pooled.shape[-1])
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(pooled).all() or (norms <= 0).any():
            raise VectorError("invalid_embedding_value")
        return [
            (row / norm).astype("<f4").tobytes() for row, norm in zip(pooled, norms)
        ]


class OnlineEmbedderConfig(BaseModel):
    """Configuration for an OpenAI-compatible /v1/embeddings endpoint."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "openai_compatible"
    model: str = Field(min_length=1)
    base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    api_key_env: str = Field(default="EVAL_EMBED_API_KEY", min_length=1)
    dimensions: int | None = Field(default=None, ge=16, le=8192)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    batch_size: int = Field(default=32, ge=1, le=256)
    query_prefix: str = ""
    passage_prefix: str = ""
    extra_body: dict = Field(default_factory=dict)


def _default_embed_http_transport(
    base_url: str, api_key: str, payload: dict, timeout: float
) -> dict:
    endpoint = base_url.rstrip("/") + "/embeddings"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise VectorError(f"embed_http_{error.code}") from None
    except urllib.error.URLError:
        raise VectorError("embed_network_error") from None


class OpenAICompatibleEmbedder:
    """Online /v1/embeddings client (OpenAI, SiliconFlow, DashScope, Voyage, Zhipu, etc.)."""

    def __init__(
        self,
        config: OnlineEmbedderConfig,
        *,
        api_key: str,
        transport: Callable[[str, str, dict, float], dict] | None = None,
    ):
        self.config = OnlineEmbedderConfig.model_validate(config.model_dump())
        self._api_key = (api_key or "").strip()
        if not self._api_key and transport is None:
            raise VectorError(f"missing_embed_credential:{self.config.api_key_env}")
        self._transport = transport or _default_embed_http_transport
        self.dimension: int | None = self.config.dimensions
        self.identity = digest(
            "online-embed-v1",
            self.config.provider,
            self.config.base_url.rstrip("/"),
            self.config.model,
            self.config.dimensions,
            self.config.query_prefix,
            self.config.passage_prefix,
        )

    @classmethod
    def from_file(
        cls,
        config_path: Path | str,
        *,
        env_file: Path | str | None = None,
        transport: Callable[[str, str, dict, float], dict] | None = None,
    ) -> OpenAICompatibleEmbedder:
        from repoagent.models.factory import load_model_credential

        raw = Path(config_path).read_text(encoding="utf-8-sig")
        cfg = OnlineEmbedderConfig.model_validate_json(raw)
        api_key = (
            ""
            if transport is not None
            else load_model_credential(
                cfg.api_key_env, Path(env_file) if env_file is not None else None
            )
        )
        return cls(cfg, api_key=api_key, transport=transport)

    def embed(self, texts: list[str], *, query: bool = False) -> list[bytes]:
        if not texts:
            return []
        prefix = self.config.query_prefix if query else self.config.passage_prefix
        prepared = [prefix + text for text in texts]
        vectors: list[bytes] = []
        step = self.config.batch_size
        for start in range(0, len(prepared), step):
            batch = prepared[start : start + step]
            payload = {
                "model": self.config.model,
                "input": batch,
                "encoding_format": "float",
            }
            if self.config.dimensions is not None:
                payload["dimensions"] = self.config.dimensions
            if self.config.extra_body:
                payload.update(self.config.extra_body)
            response = self._transport(
                self.config.base_url,
                self._api_key,
                payload,
                self.config.timeout_seconds,
            )
            items = response.get("data") if isinstance(response, dict) else None
            if not isinstance(items, list) or len(items) != len(batch):
                raise VectorError("invalid_embedding_response")
            ordered = sorted(
                items, key=lambda item: int(item.get("index", 0)) if isinstance(item, dict) else 0
            )
            for item in ordered:
                raw_vec = item.get("embedding") if isinstance(item, dict) else None
                if not isinstance(raw_vec, list) or not raw_vec:
                    raise VectorError("invalid_embedding_response")
                floats = [float(v) for v in raw_vec]
                if self.dimension is None:
                    self.dimension = len(floats)
                vectors.append(_pack_normalized_vector(floats))
        return vectors


def _is_pinned_local_e5(directory: Path) -> bool:
    for name, expected in MODEL_HASHES.items():
        candidate = directory / name
        if not candidate.is_file():
            return False
        with candidate.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                return False
    return True


def resolve_memory_embedder(
    *,
    model_dir: Path | str | None = None,
    embed_config: Path | str | None = None,
    embed_env_file: Path | str | None = None,
) -> MemoryEmbedder | None:
    """Resolve MemP embedder: online embed_config takes precedence over local model_dir."""
    if embed_config is not None:
        return OpenAICompatibleEmbedder.from_file(
            embed_config, env_file=embed_env_file
        )
    if model_dir is not None:
        path = Path(model_dir)
        if _is_pinned_local_e5(path):
            return LocalE5(path)
        return LocalOnnxEmbedder(path)
    return None
