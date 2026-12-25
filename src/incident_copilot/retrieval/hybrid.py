"""Hybrid retrieval: vector search and keyword search, merged with Reciprocal Rank Fusion.

RRF uses only each chunk's position in each list, because cosine similarity and `ts_rank` are
on different scales and cannot be added: score(chunk) = sum over lists of 1 / (RRF_K + rank).
There are no weights to tune.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from incident_copilot.embeddings import Embedder
from incident_copilot.retrieval.base import Filters, Hit
from incident_copilot.retrieval.keyword import KeywordRetriever
from incident_copilot.retrieval.vector import VectorRetriever

RRF_K = 60  # the usual constant (Cormack et al., 2009); not tuned here
# Depth of each list before merging, so a chunk ranked 9th-24th in both lists can still win.
CANDIDATES_PER_LIST = 24


def rrf_merge(vector_hits: Sequence[Hit], keyword_hits: Sequence[Hit]) -> list[Hit]:
    """Both lists (best first) merged by RRF score. Equal scores are ordered by similarity to
    the question, then path and chunk index, so the order never depends on chance."""
    merged: dict[str, Hit] = {}
    for name, hits in (("vector_rank", vector_hits), ("keyword_rank", keyword_hits)):
        for rank, h in enumerate(hits, start=1):
            seen = merged.get(h.chunk_id, h)
            scores = {**h.scores, **seen.scores, name: rank}
            scores["rrf_score"] = seen.scores.get("rrf_score", 0.0) + 1 / (RRF_K + rank)
            merged[h.chunk_id] = replace(seen, scores=scores)
    ordered = sorted(merged.values(), key=lambda h: (-h.scores["rrf_score"], -h.score, h.path,
                                                     h.chunk_index))
    return [replace(h, rank=i) for i, h in enumerate(ordered, start=1)]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.vector = VectorRetriever(embedder)
        self.keyword = KeywordRetriever(embedder)

    def retrieve(self, question: str, k: int, filters: Filters | None = None) -> list[Hit]:
        self.last_question_vec = self.embedder.embed_query(question)
        return self.search(question, self.last_question_vec, k, filters)

    def search(self, question: str, question_vec: np.ndarray, k: int,
               filters: Filters | None = None) -> list[Hit]:
        depth = max(k, CANDIDATES_PER_LIST)
        vector_hits = self.vector.search(question_vec, depth, filters)
        # Equal distances come back in arbitrary order; fix it before ranks are assigned.
        vector_hits.sort(key=lambda h: (h.scores["vector_distance"], h.path, h.chunk_index))
        keyword_hits = self.keyword.search(question, question_vec, depth, filters)
        return rrf_merge(vector_hits, keyword_hits)[:k]
