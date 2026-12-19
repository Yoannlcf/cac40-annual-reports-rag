"""Hybrid search: combine keyword search (BM25) and semantic search.

The two methods fail on different questions: BM25 finds exact figures
("12 225", "14,7 %") but misses reformulations ("Qui dirige..." vs
"Directeur Général"); embeddings do the opposite. We merge their rankings.

Reciprocal Rank Fusion (RRF): every result gets 1 / (k + rank) from each
list it appears in, and we sort by the sum. It only uses RANKS, not
scores, so we never have to compare a BM25 score (0 to 30) with a cosine
similarity (0.8 to 0.9). k = 60 is the value of the original paper
(Cormack et al., 2009): it softens the gap between 1st and 2nd place.
"""

from collections.abc import Callable, Hashable, Sequence

RRF_K = 60


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = RRF_K) -> list[Hashable]:
    """Fuse several rankings (best first). Inside one ranking, duplicates
    are dropped first (5 chunks of page 24 = page 24 once, at its best rank)."""
    scores: dict[Hashable, float] = {}
    for ranking in rankings:
        unique = list(dict.fromkeys(ranking))  # keeps the first occurrence
        for rank, item in enumerate(unique, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # sort by score, ties broken by first appearance (stable sort)
    return sorted(scores, key=lambda item: -scores[item])


def hybrid_retriever(*retrievers: Callable[[dict], list], k: int = RRF_K) -> Callable[[dict], list]:
    """A retriever that asks each retriever and fuses their answers with RRF."""

    def retrieve(q: dict) -> list:
        return rrf([r(q) for r in retrievers], k=k)

    return retrieve
