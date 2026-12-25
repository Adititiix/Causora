"""Vector retrieval and the error-link retriever against a real (throwaway) Postgres."""

import shutil

import numpy as np
import pytest

from fakes import CountingEmbedder
from incident_copilot.config import Settings
from incident_copilot.embeddings import HashingEmbedder
from incident_copilot.ingestion import ingest_paths
from incident_copilot.retrieval import (
    ErrorLinkRetriever,
    Filters,
    Retriever,
    VectorRetriever,
    get_retriever,
    keyword,
)
from incident_copilot.retrieval.date_aware import clear_log_catalog_cache
from incident_copilot.retrieval.evidence import clear_resolution_cache

pytestmark = pytest.mark.db

KEYERROR_LOG = "logs/orders_etl/2026-09-04__transform_orders.log"


@pytest.fixture
def indexed(ingest_db, dataset, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(dataset["root"], root)
    ingest_paths(embedder=CountingEmbedder(), data_dir=root)
    return root


def test_retrievers_implement_the_protocol():
    e = HashingEmbedder()
    assert isinstance(VectorRetriever(e), Retriever)
    assert isinstance(ErrorLinkRetriever(e), Retriever)
    assert isinstance(get_retriever("vector", e), VectorRetriever)
    with pytest.raises(ValueError):
        get_retriever("bm25", e)


def test_vector_ranking_puts_the_matching_chunk_first(indexed):
    hits = VectorRetriever(HashingEmbedder()).retrieve(
        "KeyError customer_tier transform_orders orders_etl normalize_loyalty", 5)
    # The matching log is in the top 3 (alongside documents about the same rename, such as
    # INC-2041 and the column-renamed runbook) and ahead of unrelated documents.
    assert KEYERROR_LOG in [h.path for h in hits[:3]]
    unrelated = VectorRetriever(HashingEmbedder()).retrieve(
        "KeyError customer_tier transform_orders orders_etl normalize_loyalty", 300)
    rank = {h.path: h.rank for h in reversed(unrelated)}
    assert rank[KEYERROR_LOG] < rank["runbooks/disk-full.md"]


def test_scores_are_cosine_similarity_sorted_with_ranks(indexed):
    e = HashingEmbedder()
    question = "disk full no space left on device"
    hits = VectorRetriever(e).retrieve(question, 7)
    assert [h.rank for h in hits] == list(range(1, 8))
    sims = [h.scores["vector_similarity"] for h in hits]
    assert sims == sorted(sims, reverse=True)
    q = e.embed_query(question)
    for h in hits:
        assert h.scores["vector_similarity"] == pytest.approx(1 - h.scores["vector_distance"])
        assert h.score == h.scores["vector_similarity"]
        expected = float(np.dot(q, e.embed_documents([h.text])[0]))
        assert h.scores["vector_similarity"] == pytest.approx(expected, abs=1e-4)


def test_hits_carry_chunk_metadata(indexed):
    hits = VectorRetriever(HashingEmbedder()).retrieve("transform_orders failed", 10,
                                                       Filters(source_types=("log",)))
    assert hits and all(h.source_type == "log" for h in hits)
    for h in hits:
        assert h.ts_start is not None and h.ts_start <= h.ts_end
        assert h.metadata["task"] and h.metadata["chunk_key"] == f"{h.path}#{h.chunk_index}"
        assert len(h.content_hash) == 64 and h.chunk_id and h.document_id


def test_source_type_filter(indexed):
    hits = VectorRetriever(HashingEmbedder()).retrieve(
        "KeyError customer_tier", 10, Filters(source_types=("runbook", "schema")))
    assert len(hits) == 10
    assert {h.source_type for h in hits} <= {"runbook", "schema"}


def test_pipeline_filter_includes_runbooks_that_apply_to_it(indexed):
    hits = VectorRetriever(HashingEmbedder()).retrieve(
        "KeyError column renamed", 40, Filters(pipeline="customer_360"))
    assert hits
    for h in hits:
        assert (h.pipeline_name == "customer_360"
                or "customer_360" in h.metadata.get("pipelines", [])), h.path
    paths = {h.path for h in hits}
    assert "runbooks/column-renamed-upstream.md" in paths  # applies to customer_360
    assert not any(p.startswith("logs/orders_etl/") for p in paths)


def test_filters_that_match_nothing_return_no_hits(indexed):
    assert VectorRetriever(HashingEmbedder()).retrieve(
        "anything", 5, Filters(pipeline="no_such_pipeline")) == []


# ---- error link ---------------------------------------------------------------------------


@pytest.fixture
def tiny(ingest_db, tmp_path):
    """A corpus where the question shares words with the log but not with the runbook."""
    root = tmp_path / "data"
    (root / "logs" / "p1").mkdir(parents=True)
    (root / "runbooks").mkdir()
    (root / "logs" / "p1" / "2026-01-01__t1.log").write_text(
        "[2026-01-01T02:00:00.000+0000] {x.py:1} INFO - Starting attempt 1 of 1\n"
        "[2026-01-01T02:00:05.000+0000] {x.py:1} ERROR - Task failed with exception\n"
        "Traceback (most recent call last):\n"
        '  File "/dags/t1.py", line 3, in t1\n'
        "    ratio = a / b\n"
        "ZeroDivisionError: division by zero\n"
        "[2026-01-01T02:00:06.000+0000] {x.py:1} INFO - Marking task as FAILED.\n",
        encoding="utf-8")
    (root / "runbooks" / "division.md").write_text(
        "# Runbook: Arithmetic\n\n## Symptoms\n\n- ZeroDivisionError: division by zero\n",
        encoding="utf-8")
    (root / "runbooks" / "other.md").write_text(
        "# Runbook: Network\n\n## Symptoms\n\n- Connection reset by peer\n", encoding="utf-8")
    ingest_paths(embedder=HashingEmbedder(), data_dir=root)
    return root


QUESTION = "Why did t1 in p1 fail on 2026-01-01 attempt"


def test_error_link_adds_the_runbook_named_by_the_logs_exception(tiny):
    e = HashingEmbedder()
    plain = VectorRetriever(e).retrieve(QUESTION, 2, Filters(source_types=("log",)))
    assert plain[0].path == "logs/p1/2026-01-01__t1.log"

    hits = ErrorLinkRetriever(e).retrieve(QUESTION, 3)
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1)) and len(hits) <= 3
    linked = [h for h in hits if h.origin == "error_link"]
    assert [h.path for h in linked] == ["runbooks/division.md"]
    link = linked[0]
    assert link.linked_from == "logs/p1/2026-01-01__t1.log"
    log_pos = next(i for i, h in enumerate(hits) if h.path == link.linked_from)
    assert hits[log_pos + 1] is link  # placed right after its log
    # vector_similarity stays similarity to the QUESTION; the link score is separate.
    q = e.embed_query(QUESTION)
    expected = float(np.dot(q, e.embed_documents([link.text])[0]))
    assert link.scores["vector_similarity"] == pytest.approx(expected, abs=1e-4)
    assert link.scores["link_similarity"] > link.scores["vector_similarity"]


def test_error_link_respects_a_source_type_filter_without_runbooks(tiny):
    hits = ErrorLinkRetriever(HashingEmbedder()).retrieve(QUESTION, 3,
                                                          Filters(source_types=("log",)))
    assert all(h.origin == "vector" and h.source_type == "log" for h in hits)


def test_error_link_never_exceeds_k_or_duplicates(indexed):
    hits = ErrorLinkRetriever(HashingEmbedder()).retrieve(
        "Why did the transform_orders task in the orders_etl pipeline fail on 2026-09-04?", 5)
    assert len(hits) == 5
    assert len({h.chunk_id for h in hits}) == 5
    assert [h.rank for h in hits] == [1, 2, 3, 4, 5]


# ---- the default retriever is unchanged ---------------------------------------------------

# (path, section, origin) of the top 8, recorded with the code as it was BEFORE keyword and
# hybrid search were added (commit f6d89f3), on this dataset with the fake embedder.
DEFAULT_BEFORE_HYBRID = {
    "Why did the transform_orders task in the orders_etl pipeline fail on 2026-09-04?": [
        ("incidents/INC-2041.md", "Summary", "vector"),
        ("incidents/INC-2032.md", "Summary", "vector"),
        ("incidents/INC-2034.md", "Summary", "vector"),
        ("incidents/INC-2040.md", "Summary", "vector"),
        ("incidents/INC-2033.md", "Summary", "vector"),
        ("incidents/INC-2031.md", "Summary", "vector"),
        ("incidents/INC-2035.md", "Summary", "vector"),
        ("incidents/INC-2041.md", "Root cause", "cause_section"),
    ],
    "How do I fix a KeyError after an upstream column was renamed?": [
        ("runbooks/column-renamed-upstream.md", "Likely causes", "vector"),
        ("runbooks/column-renamed-upstream.md", "Symptoms", "vector"),
        ("incidents/INC-2041.md", "Root cause", "vector"),
        ("runbooks/dependency-version-conflict.md", "Likely causes", "vector"),
        ("incidents/INC-2035.md", "Root cause", "vector"),
        ("schemas/orders_raw.md", "orders_raw", "vector"),
        ("runbooks/not-null-violation.md", "Symptoms", "vector"),
        ("schemas/customer_360.md", "customer_360", "related_document"),
    ],
    "What does INC-2041 say about customer_tier?": [
        ("incidents/INC-2041.md", "Root cause", "vector"),
        ("schemas/customer_360.md", "customer_360", "vector"),
        ("logs/customer_360/2026-09-12__load_customer_360.log", "run summary", "vector"),
        ("runbooks/deadlock-detected.md", "Symptoms", "error_link"),
        ("logs/customer_360/2026-09-16__load_customer_360.log", "run summary", "vector"),
        ("runbooks/not-null-violation.md", "Symptoms", "error_link"),
        ("logs/customer_360/2026-09-22__join_loyalty.log", "run summary", "vector"),
        ("logs/customer_360/2026-08-19__build_customer_profile.log", "run summary", "vector"),
    ],
}


def test_default_retriever_returns_exactly_what_it_did_before_hybrid(indexed, monkeypatch):
    def no_keyword_search(*args, **kwargs):
        raise AssertionError("the default retriever must not run a keyword search")

    monkeypatch.setattr(keyword.KeywordRetriever, "search", no_keyword_search)
    clear_log_catalog_cache()
    clear_resolution_cache()
    try:
        r = get_retriever(Settings.model_fields["retriever"].default, HashingEmbedder())
        for question, expected in DEFAULT_BEFORE_HYBRID.items():
            hits = r.retrieve(question, 8)
            assert [(h.path, h.section, h.origin) for h in hits] == expected, question
            assert all("rrf_score" not in h.scores for h in hits)
    finally:
        clear_log_catalog_cache()
        clear_resolution_cache()
