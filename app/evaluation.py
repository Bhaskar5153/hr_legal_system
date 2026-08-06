import json
import math
import re
import time
from pathlib import Path

import numpy as np

from app.models import Chunk


def similarity_scores(query: np.ndarray, matrix: np.ndarray, metric: str) -> np.ndarray:
    if metric == "cosine":
        denominator = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
        return (matrix @ query) / np.maximum(denominator, 1e-12)
    if metric == "euclidean":
        return -np.linalg.norm(matrix - query, axis=1)
    if metric == "manhattan":
        return -np.abs(matrix - query).sum(axis=1)
    raise ValueError(f"Unsupported metric: {metric}")


def retrieval_metrics(ranked_ids: list[str], relevant_ids: set[str], k: int) -> dict[str, float]:
    top = ranked_ids[:k]
    hits = [1 if item in relevant_ids else 0 for item in top]
    first = next((i + 1 for i, hit in enumerate(hits) if hit), None)
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant_ids), k)))
    return {
        f"precision@{k}": sum(hits) / k,
        f"recall@{k}": sum(hits) / max(len(relevant_ids), 1),
        "mrr": 1 / first if first else 0.0,
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
    }


def resolve_relevant(chunks: list[Chunk], labels: list[dict]) -> set[str]:
    relevant = {
        chunk.id
        for chunk in chunks
        for label in labels
        if chunk.act.casefold() == label["act"].casefold()
        and chunk.section_number.casefold() == label["section_number"].casefold()
    }
    if labels and not relevant:
        expected = ", ".join(
            f"{label['act']} §{label['section_number']}" for label in labels
        )
        raise ValueError(
            f"Evaluation label does not exist in the loaded corpus: {expected}"
        )
    return relevant


def citation_metrics(answer: str, source_count: int) -> dict[str, float]:
    citations = [int(value) for value in re.findall(r"\[S(\d+)\]", answer)]
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", answer) if len(x.split()) >= 5]
    cited_sentences = sum(bool(re.search(r"\[S\d+\]", sentence)) for sentence in sentences)
    return {
        "citation_validity": (
            sum(1 <= value <= source_count for value in citations) / len(citations)
            if citations else 0.0
        ),
        "citation_coverage": cited_sentences / len(sentences) if sentences else 0.0,
    }


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}