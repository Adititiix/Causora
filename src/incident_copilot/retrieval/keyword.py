"""Keyword retrieval: Postgres full-text search over the generated `chunks.tsv` column.

This is NOT BM25: `ts_rank` has no inverse document frequency, so a rare error name weighs no
more than a common word.

`tsv` uses the 'simple' configuration: lower-cased, no stemming, no stop words. Postgres splits
identifiers (customer_tier -> customer, tier; INC-2045 -> inc, -2045), but `to_tsquery` splits a
quoted query term the same way and requires the parts to be adjacent ('customer' <-> 'tier'),
so identifiers still match as written. Known gap: a dotted name is ONE token, so
`UniqueViolation` does not match text that only has `psycopg2.errors.UniqueViolation`.
"""

import re

import numpy as np

from incident_copilot.db import connect
from incident_copilot.embeddings import Embedder
from incident_copilot.retrieval.base import Filters, Hit
from incident_copilot.retrieval.vector import COLUMNS_SQL, FILTER_SQL, filter_params, row_to_hit

# Words, with identifiers kept whole: customer_tier, INC-2045, 2026-09-04, oom-killed.md.
_TERM_RE = re.compile(r"\w+(?:[-./]\w+)*")
# English function words. 'simple' keeps them, so without this list "why did the" would match
# nearly every chunk. Domain words (task, pipeline, failed) are deliberately not listed.
STOP_WORDS = frozenset("""
    a about an and any are as at be been but by can could did do does for from had has have how
    i if in into is it its me my of on or our should so than that the their them then there
    these they this to was we were what when where which while who why will with would you your
""".split())

# ts_rank, not ts_rank_cd: with OR-ed terms every single word is a complete "cover", so
# ts_rank_cd just counts occurrences and one repeated common word beats a chunk that contains
# several of the terms. ts_rank gives repeats diminishing returns.
_SQL = f"""
SELECT {COLUMNS_SQL},
       c.embedding <=> %(q)s AS distance,
       ts_rank(c.tsv, query) AS keyword_score
FROM chunks c
JOIN documents d ON d.id = c.document_id
CROSS JOIN to_tsquery('simple', %(tsquery)s) AS query
WHERE c.tsv @@ query
  AND {FILTER_SQL}
ORDER BY keyword_score DESC, distance, d.path, c.chunk_index
LIMIT %(k)s
"""


def build_tsquery(question: str) -> str | None:
    """The question's terms OR-ed as `to_tsquery` input, or None if nothing is searchable.

    OR, because `plainto_tsquery` requires every word of the question in one chunk. Safe by
    construction: a term holds only word characters and - . / between them, so it can never
    contain a quote or a tsquery operator, and each one is quoted. The result is also passed
    to Postgres as a bound parameter, never formatted into SQL."""
    terms = dict.fromkeys(t.lower() for t in _TERM_RE.findall(question))
    kept = [t for t in terms
            if t not in STOP_WORDS and any(ch.isalnum() for ch in t)
            and (len(t) > 1 or t.isdigit())]
    return " | ".join(f"'{t}'" for t in kept) or None


class KeywordRetriever:
    name = "keyword"

    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def retrieve(self, question: str, k: int, filters: Filters | None = None) -> list[Hit]:
        # Ranking does not use the embedding. It is needed because every Hit reports its
        # similarity to the question, which is what the refusal gate reads.
        self.last_question_vec = self.embedder.embed_query(question)
        return self.search(question, self.last_question_vec, k, filters)

    def search(self, question: str, question_vec: np.ndarray, k: int,
               filters: Filters | None = None) -> list[Hit]:
        """The k best keyword matches (fewer if fewer chunks contain any term)."""
        tsquery = build_tsquery(question)
        if tsquery is None:
            return []
        params = {"q": question_vec, "tsquery": tsquery, "k": k, **filter_params(filters)}
        with connect() as conn:
            rows = conn.execute(_SQL, params).fetchall()
        return [row_to_hit(r, rank, {"vector_similarity": round(1.0 - float(r[12]), 6),
                                     "vector_distance": round(float(r[12]), 6),
                                     "keyword_score": float(r[13]), "keyword_rank": rank},
                           origin="keyword")
                for rank, r in enumerate(rows, start=1)]
