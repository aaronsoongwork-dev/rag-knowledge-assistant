"""Retrieval evaluation: Hit@1, Recall@k (hit rate) and MRR@k over a labelled question set.

A retrieved chunk counts as relevant when it comes from the expected file AND contains the
expected key phrase, so "right document, wrong section" is a miss.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.models import Chunk


@dataclass(frozen=True)
class EvalItem:
    question: str
    filename: str
    phrase: str

    def is_relevant(self, chunk: Chunk) -> bool:
        return chunk.filename == self.filename and self.phrase.lower() in chunk.text.lower()


@dataclass
class EvalReport:
    name: str
    k: int
    hit_at_1: float
    recall_at_k: float
    mrr: float
    misses: list[str] = field(default_factory=list)

    def row(self) -> str:
        return f"| {self.name:<22} | {self.hit_at_1:6.1%} | {self.recall_at_k:8.1%} | {self.mrr:6.3f} |"


def load_dataset(path: Path) -> list[EvalItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalItem(question=r["question"], filename=r["filename"], phrase=r["phrase"]) for r in raw]


def first_relevant_rank(item: EvalItem, chunks: Sequence[Chunk]) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if item.is_relevant(chunk):
            return rank
    return None


def evaluate(name: str, items: Sequence[EvalItem], retrieve: Callable[[str], Sequence[Chunk]], k: int) -> EvalReport:
    if not items:
        raise ValueError("empty evaluation set")
    hits1 = hits_k = 0
    reciprocal_sum = 0.0
    misses = []
    for item in items:
        rank = first_relevant_rank(item, list(retrieve(item.question))[:k])
        if rank is None:
            misses.append(item.question)
            continue
        hits_k += 1
        hits1 += rank == 1
        reciprocal_sum += 1.0 / rank
    n = len(items)
    return EvalReport(name=name, k=k, hit_at_1=hits1 / n, recall_at_k=hits_k / n, mrr=reciprocal_sum / n, misses=misses)


def table(reports: Sequence[EvalReport]) -> str:
    k = reports[0].k if reports else 0
    lines = [
        f"| {'retriever':<22} | {'Hit@1':>6} | {f'Recall@{k}':>8} | {f'MRR@{k}':>6} |",
        f"|{'-' * 24}|{'-' * 8}|{'-' * 10}|{'-' * 8}|",
    ]
    lines += [r.row() for r in reports]
    return "\n".join(lines)
