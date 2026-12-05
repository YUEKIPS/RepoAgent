"""AveFact + FTS5 BM25 hybrid retrieval and Top-k / prompt-budget controller."""

import json
import math
import struct

from repoagent.graph_v3.index import json_text

from .desensitize import extract_heuristic_factors, infer_task_type
from .llm import MemoryLLM
from .models import MemoryConfig, MemoryEntry, MemoryMode, RecalledMemory, TaskType
from .store import MemoryStore

KEYWORD_SYSTEM = (
    "You are a procedural-memory query factor extractor for code repository Q&A. "
    "Given the user question (in any language), extract 3 to 6 concise ENGLISH procedural key_facts "
    "describing the task type, underlying software mechanism, and investigation target. "
    "Do NOT include repository names, concrete file paths, or filler stopwords. "
    'Return JSON only: {"task_type":"location|flow|exception|cross_layer|unanswerable|general",'
    '"key_facts":["english phrase 1","english phrase 2"]}'
)


def cosine_bytes(left: bytes, right: bytes) -> float:
    if not left or not right or len(left) != len(right) or len(left) % 4 != 0:
        return 0.0
    dim = len(left) // 4
    a = struct.unpack(f"<{dim}f", left)
    b = struct.unpack(f"<{dim}f", right)
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if not math.isfinite(dot):
        return 0.0
    return max(0.0, min(1.0, dot))


def avefact_similarity(query_vecs: list[bytes], fact_vecs: list[bytes]) -> float:
    """Compute MemP AveFact similarity: mean best-match cosine across query factors."""
    if not query_vecs or not fact_vecs:
        return 0.0
    totals = 0.0
    for qvec in query_vecs:
        totals += max(cosine_bytes(qvec, fvec) for fvec in fact_vecs)
    return totals / len(query_vecs)


def extract_query_factors(
    question: str,
    *,
    llm: MemoryLLM | None = None,
    use_llm: bool = False,
) -> tuple[list[str], TaskType]:
    heuristic_type = infer_task_type(question)
    if use_llm and llm is not None:
        try:
            raw = llm.complete_json(
                KEYWORD_SYSTEM,
                json.dumps({"question": question}, ensure_ascii=False),
                max_tokens=256,
            )
            task_type = raw.get("task_type", heuristic_type)
            if task_type not in {
                "location", "flow", "exception", "cross_layer", "unanswerable", "general"
            }:
                task_type = heuristic_type
            facts = [
                str(item).strip()
                for item in (raw.get("key_facts") or [])
                if str(item).strip()
            ][:6]
            if facts:
                return facts, task_type
        except Exception:
            pass
    return extract_heuristic_factors(question, heuristic_type), heuristic_type


def format_entry_for_prompt(entry: MemoryEntry, mode: MemoryMode) -> dict:
    base = {
        "memory_id": entry.memory_id,
        "scope": entry.scope,
        "task_type": entry.task_type,
        "title": entry.title,
    }
    if mode in {"script", "proceduralization"} and entry.script:
        base["script"] = list(entry.script)
    if mode in {"trajectory", "proceduralization"} and entry.trajectory_exemplar:
        base["trajectory_exemplar"] = [
            step.model_dump(mode="json") for step in entry.trajectory_exemplar
        ]
    if entry.anti_patterns:
        base["anti_patterns"] = list(entry.anti_patterns)
    return base


def pack_prompt_entries(
    recalled: list[RecalledMemory],
    *,
    mode: MemoryMode,
    max_prompt_bytes: int,
) -> tuple[list[dict], int]:
    if mode == "off" or not recalled:
        return [], 0
    packed: list[dict] = []
    used = 0
    for item in recalled:
        rendered = format_entry_for_prompt(item.entry, mode)
        size = len(json_text(rendered).encode("utf-8"))
        if packed and used + size > max_prompt_bytes:
            break
        if not packed and size > max_prompt_bytes:
            # Always trim exemplar first before dropping the top-1 memory completely.
            trimmed = dict(rendered)
            trimmed.pop("trajectory_exemplar", None)
            size = len(json_text(trimmed).encode("utf-8"))
            if size <= max_prompt_bytes:
                packed.append(trimmed)
                used = size
            break
        packed.append(rendered)
        used += size
    return packed, used


class MemoryRetriever:
    def __init__(self, store: MemoryStore, *, embedder=None):
        self.store = store
        self.embedder = embedder

    def ensure_entry_vectors(self, entries: list[MemoryEntry]) -> dict[str, list[bytes]]:
        if self.embedder is None or not entries:
            return {}
        embedder_id = getattr(self.embedder, "identity", type(self.embedder).__name__)
        grouped = self.store.get_fact_vectors(
            [entry.memory_id for entry in entries], embedder_id
        )
        missing_refs: list[tuple[str, int, str]] = []
        vectors_by_id: dict[str, dict[int, bytes]] = {}
        for entry in entries:
            rows = grouped.get(entry.memory_id) or [
                (idx, fact, None) for idx, fact in enumerate(entry.key_facts)
            ]
            slot = vectors_by_id.setdefault(entry.memory_id, {})
            for idx, fact_text, vec in rows:
                if vec is None:
                    missing_refs.append((entry.memory_id, idx, fact_text))
                else:
                    slot[idx] = vec
        if missing_refs:
            embedded = self.embedder.embed(
                [text for _, _, text in missing_refs], query=False
            )
            by_mem: dict[str, list[tuple[int, bytes]]] = {}
            for (memory_id, idx, _), vec in zip(missing_refs, embedded, strict=True):
                vectors_by_id[memory_id][idx] = vec
                by_mem.setdefault(memory_id, []).append((idx, vec))
            for memory_id, items in by_mem.items():
                self.store.update_fact_vectors(memory_id, embedder_id, items)
        return {
            memory_id: [slot[idx] for idx in sorted(slot)]
            for memory_id, slot in vectors_by_id.items()
        }

    def retrieve(
        self,
        question: str,
        *,
        repo_key: str | None,
        config: MemoryConfig,
        llm: MemoryLLM | None = None,
    ) -> tuple[list[RecalledMemory], dict]:
        if config.mode == "off" or config.top_k <= 0:
            return [], {
                "backend": "disabled",
                "factors": [],
                "task_type": infer_task_type(question),
                "candidates": 0,
            }
        factors, task_type = extract_query_factors(
            question, llm=llm, use_llm=config.use_llm_keywords
        )
        if config.scope == "layered":
            candidates = self.store.list_entries(
                repo_key=repo_key, status="active", include_global_with_repo=True
            )
        elif config.scope == "repo":
            candidates = (
                self.store.list_entries(
                    scope="repo", repo_key=repo_key, status="active"
                )
                if repo_key
                else []
            )
        else:
            candidates = self.store.list_entries(scope="global", status="active")

        if not candidates:
            return [], {
                "backend": "empty",
                "factors": factors,
                "task_type": task_type,
                "candidates": 0,
            }

        fts_query = " ".join([question, *factors])
        bm25_scores = self.store.fts_search(fts_query, limit=max(32, config.top_k * 8))

        query_vecs: list[bytes] = []
        vectors_by_id: dict[str, list[bytes]] = {}
        vec_scores: dict[str, float] | None = None
        backend = "bm25_only"
        if self.embedder is not None:
            try:
                query_vecs = self.embedder.embed(factors, query=True)
                vectors_by_id = self.ensure_entry_vectors(candidates)
                embedder_id = getattr(
                    self.embedder, "identity", type(self.embedder).__name__
                )
                if getattr(self.store, "vec_enabled", False) and query_vecs:
                    vec_scores = self.store.vec_search_facts(
                        query_vecs,
                        embedder_id=embedder_id,
                        candidate_ids={entry.memory_id for entry in candidates},
                        per_query_k=max(48, config.top_k * 16),
                    )
                if vec_scores is not None:
                    backend = "sqlite_vec_avefact_bm25"
                else:
                    backend = "avefact_bm25_hybrid"
            except Exception as error:
                backend = f"bm25_fallback:{type(error).__name__}"
                query_vecs = []
                vec_scores = None

        scored: list[tuple[float, float | None, float, MemoryEntry]] = []
        for entry in candidates:
            bm25 = bm25_scores.get(entry.memory_id, 0.0)
            avefact: float | None = None
            if vec_scores is not None and entry.memory_id in vec_scores:
                avefact = vec_scores[entry.memory_id]
                base = 0.72 * avefact + 0.28 * bm25
            elif query_vecs and vectors_by_id.get(entry.memory_id):
                avefact = avefact_similarity(query_vecs, vectors_by_id[entry.memory_id])
                base = 0.72 * avefact + 0.28 * bm25
            else:
                # Lexical fallback: BM25 + factor overlap bonus when FTS misses short cues.
                overlap = _factor_overlap(factors, entry.key_facts)
                base = 0.7 * bm25 + 0.3 * overlap
            # Mild structural bonuses for task-type match, repo-scope specificity, and track record.
            type_bonus = (
                0.08
                if task_type != "general" and entry.task_type == task_type
                else 0.0
            )
            repo_bonus = (
                0.08
                if config.scope == "layered"
                and entry.scope == "repo"
                and repo_key
                and entry.repo_key == repo_key
                else 0.0
            )
            quality_adj = 0.0
            if entry.stats.hits >= 2:
                quality_adj = 0.04 * (entry.stats.success_rate - entry.stats.effective_fail_rate)
            final = max(0.0, min(1.0, base + type_bonus + repo_bonus + quality_adj))
            if avefact is not None:
                if avefact >= config.vector_min_score and final >= max(
                    config.min_score, config.vector_min_score
                ):
                    scored.append((final, avefact, bm25, entry))
            elif final >= config.min_score:
                scored.append((final, avefact, bm25, entry))

        scored.sort(key=lambda item: (-item[0], -item[3].stats.success_rate, item[3].memory_id))
        selected: list[tuple[float, float | None, float, MemoryEntry]] = []
        for item in scored:
            if len(selected) >= config.top_k:
                break
            _final, item_avefact, _bm25, _entry = item
            if (
                selected
                and item_avefact is not None
                and item_avefact < config.second_entry_min_score
            ):
                continue
            selected.append(item)
        recalled = [
            RecalledMemory(
                entry=entry,
                score=round(final, 4),
                avefact_score=round(avefact, 4) if avefact is not None else None,
                bm25_score=round(bm25, 4),
                rank=idx,
            )
            for idx, (final, avefact, bm25, entry) in enumerate(selected, start=1)
        ]
        return recalled, {
            "backend": backend,
            "factors": factors,
            "task_type": task_type,
            "candidates": len(candidates),
        }


def _factor_overlap(query_factors: list[str], entry_facts: list[str]) -> float:
    if not query_factors or not entry_facts:
        return 0.0
    q_tokens = {f.lower() for f in query_factors if f}
    e_text = " ".join(entry_facts).lower()
    if not q_tokens:
        return 0.0
    hits = sum(1 for token in q_tokens if token in e_text)
    return hits / len(q_tokens)
