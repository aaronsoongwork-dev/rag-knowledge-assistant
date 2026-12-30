"""Reciprocal Rank Fusion (Cormack et al., 2009).

    RRF(d) = sum over result lists L of 1 / (k + rank_L(d))      (rank starts at 1)

RRF only looks at ranks, never raw scores, so it can merge BM25 scores (unbounded) with cosine
similarities (-1..1) without any normalisation. k (default 60) damps the influence of the very top
ranks so one list cannot dominate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


@dataclass
class FusedHit:
    id: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # list name -> 1-based rank in that list


def reciprocal_rank_fusion(ranked_lists: Mapping[str, Sequence[str]], k: int = 60) -> list[FusedHit]:
    if k <= 0:
        raise ValueError("k must be positive")
    hits: dict[str, FusedHit] = {}
    for list_name, ids in ranked_lists.items():
        seen: set[str] = set()
        rank = 0
        for doc_id in ids:
            if doc_id in seen:  # ignore duplicates inside one list
                continue
            seen.add(doc_id)
            rank += 1
            hit = hits.setdefault(doc_id, FusedHit(id=doc_id, score=0.0))
            hit.score += 1.0 / (k + rank)
            hit.ranks[list_name] = rank
    # Ties broken by best individual rank, then id, so results are deterministic.
    return sorted(hits.values(), key=lambda h: (-h.score, min(h.ranks.values()), h.id))
