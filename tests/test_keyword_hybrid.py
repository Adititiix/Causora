"""Keyword query builder, Reciprocal Rank Fusion, and a keyword-only match in Postgres.

Filters, error links and evidence selection on a hybrid base are in
test_date_aware_retrieval.py; score logging is in test_query_history.py.
"""

import numpy as np
import psycopg
import pytest

from incident_copilot.config import Settings
from incident_copilot.ingestion import ingest_paths
from incident_copilot.retrieval import (
    HybridRetriever,
    KeywordRetriever,
    Retriever,
    VectorRetriever,
    get_retriever,
)
from incident_copilot.retrieval.base import Hit
from incident_copilot.retrieval.hybrid import RRF_K, rrf_merge
from incident_copilot.retrieval.keyword import build_tsquery

INJECTION = "'; DROP TABLE chunks; --"

# ---- query builder ------------------------------------------------------------------------


@pytest.mark.parametrize("question,expected", [
    # identifiers stay whole; function words go; terms are OR-ed
    ("Why did customer_tier break INC-2045?", "'customer_tier' | 'break' | 'inc-2045'"),
    ("KeyError: 'customer_tier'", "'keyerror' | 'customer_tier'"),
    ("fail on 2026-09-04?", "'fail' | '2026-09-04'"),
    ("see runbooks/oom-killed.md.", "'see' | 'runbooks/oom-killed.md'"),
    ("psycopg2.errors.UniqueViolation", "'psycopg2.errors.uniqueviolation'"),
    ("KeyError keyerror KEYERROR", "'keyerror'"),  # no duplicates
    # very short questions
    ("S3", "'s3'"),
    ("429", "'429'"),
    ("x", None),
    # nothing to search for
    ("", None),
    ("   \n", None),
    ("why did it?", None),
    ("?!& | () <-> :* ___ --", None),
    # tsquery operators, quotes and backslashes never get through
    ("a & b | !oom:* <-> (disk)", "'oom' | 'disk'"),
    ("it''s \\' broken\x00", "'broken'"),
    (INJECTION, "'drop' | 'table' | 'chunks'"),
])
def test_build_tsquery(question, expected):
    assert build_tsquery(question) == expected


# ---- RRF ----------------------------------------------------------------------------------


def hit(name, similarity=0.5, **scores):
    return Hit(chunk_id=name, document_id=name, path=name, source_type="log", section=None,
               ts_start=None, ts_end=None, text="", chunk_index=0, content_hash=None,
               pipeline_name=None, rank=0, scores={"vector_similarity": similarity, **scores})


def test_rrf_scores_match_a_hand_computation():
    assert RRF_K == 60
    a, b, c = hit("a", 0.9), hit("b", 0.8), hit("c", 0.7)
    merged = rrf_merge([a, b, c], [hit("c", 0.7, keyword_score=0.4),
                                   hit("d", 0.1, keyword_score=0.2)])
    # c: 1/63 + 1/61. a: 1/61. b and d: 1/62 each, and b is more similar to the question.
    assert [h.chunk_id for h in merged] == ["c", "a", "b", "d"]
    assert [h.rank for h in merged] == [1, 2, 3, 4]
    assert [h.scores["rrf_score"] for h in merged] == pytest.approx(
        [0.0322664585, 0.0163934426, 0.0161290323, 0.0161290323], abs=1e-9)
    both, vector_only, _, keyword_only = (h.scores for h in merged)
    assert (both["vector_rank"], both["keyword_rank"], both["keyword_score"]) == (3, 1, 0.4)
    assert vector_only["vector_rank"] == 1 and "keyword_rank" not in vector_only
    assert keyword_only["keyword_rank"] == 2 and "vector_rank" not in keyword_only


def test_rrf_ties_are_broken_by_similarity_then_path():
    # Mirrored ranks give exactly equal scores; so do the same rank in different lists.
    assert [h.chunk_id for h in rrf_merge([hit("b"), hit("a")], [hit("a"), hit("b")])] \
        == ["a", "b"]
    assert [h.chunk_id for h in rrf_merge([hit("a", 0.2)], [hit("b", 0.6)])] == ["b", "a"]


def test_rrf_with_an_empty_list_keeps_the_other_order():
    hits = [hit("b", 0.9), hit("a", 0.8)]
    assert [h.chunk_id for h in rrf_merge(hits, [])] == ["b", "a"]
    assert [h.chunk_id for h in rrf_merge([], hits)] == ["b", "a"]
    assert rrf_merge([], []) == []


# ---- registration -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["keyword", "hybrid", "hybrid+error_link+date"])
def test_new_retrievers_are_registered_but_not_the_default(name):
    r = get_retriever(name, embedder=None)
    assert isinstance(r, Retriever) and r.name == name
    assert Settings.model_fields["retriever"].default != name


# ---- Postgres -----------------------------------------------------------------------------

NEEDLE = "runbooks/needle.md"


class BlindEmbedder:
    """Places the needle document at right angles to every question and all other text close
    to it, so vector search cannot find the needle and only the words can."""

    dim = 384
    name = "blind-test-embedder"

    def _vec(self, axis):
        v = np.zeros(self.dim, dtype=np.float32)
        v[axis] = 1.0
        return v

    def embed_documents(self, texts):
        return [self._vec(1 if "ZetaOverflowError" in t else 0) for t in texts]

    def embed_query(self, text):
        return self._vec(0)


@pytest.fixture
def needle_index(ingest_db, tmp_path):
    root = tmp_path / "data"
    (root / "runbooks").mkdir(parents=True)
    (root / NEEDLE).write_text(
        "# Runbook: Counter\n\n## Symptoms\n\n- ZetaOverflowError in batch_total\n", "utf-8")
    for i in range(30):  # more than CANDIDATES_PER_LIST
        (root / "runbooks" / f"filler-{i:02}.md").write_text(
            f"# Runbook: Filler {i}\n\n## Symptoms\n\n- Slow network\n", "utf-8")
    ingest_paths(embedder=BlindEmbedder(), data_dir=root)
    return ingest_db


@pytest.mark.db
def test_an_exact_error_name_is_found_by_keyword_and_hybrid_but_not_vector(needle_index):
    e, question = BlindEmbedder(), "What does ZetaOverflowError mean?"
    assert NEEDLE not in {h.path for h in VectorRetriever(e).retrieve(question, 24)}

    keyword = KeywordRetriever(e).retrieve(question, 8)
    assert {h.path for h in keyword} == {NEEDLE}
    assert keyword[0].scores["keyword_score"] > 0 and keyword[0].origin == "keyword"
    assert keyword[0].score == pytest.approx(0.0)  # similarity stays honest for the gate

    hybrid = HybridRetriever(e).retrieve(question, 8)
    found = next(h for h in hybrid if h.path == NEEDLE)
    assert len(hybrid) == 8 and found.origin == "keyword"
    assert found.scores["rrf_score"] == pytest.approx(1 / 61)
    assert found.scores["keyword_rank"] == 1 and "vector_rank" not in found.scores
    # Ties (all fillers are equally similar) still give the same order every time.
    assert [h.path for h in HybridRetriever(e).retrieve(question, 8)] == [h.path for h in hybrid]

    # Parts of an identifier must be adjacent and in order.
    assert KeywordRetriever(e).retrieve("batch_total", 8)
    assert KeywordRetriever(e).retrieve("total_batch", 8) == []


@pytest.mark.db
def test_hostile_and_empty_questions_are_harmless(needle_index):
    r = KeywordRetriever(BlindEmbedder())
    for question in (INJECTION, "", "why did it?", "') | ('x' & !", "a\\'b\x00"):
        assert r.retrieve(question, 8) == []
    # Without any keyword match, hybrid is the vector result.
    assert len(HybridRetriever(BlindEmbedder()).retrieve("why did it?", 8)) == 8
    with psycopg.connect(needle_index) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] > 30
