"""
Phase 4: Information Retrieval Evaluation Metrics & Vocabulary Mismatch Diagnostics.

Implements from scratch:
- Precision@k
- Recall@k
- Mean Average Precision (MAP)
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@k)
- Vocabulary Mismatch Analyzer comparing lexical (BM25) vs semantic (Dense) failures/wins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd


def precision_at_k(ranked_ids: Sequence[int], relevant_ids: Set[int], k: int) -> float:
    """Fraction of top-k retrieved documents that are relevant."""
    if k <= 0:
        return 0.0
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / float(k)


def recall_at_k(ranked_ids: Sequence[int], relevant_ids: Set[int], k: int) -> float:
    """Fraction of all relevant documents retrieved within top-k."""
    if not relevant_ids:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / float(len(relevant_ids))


def average_precision(ranked_ids: Sequence[int], relevant_ids: Set[int], k: int = 50) -> float:
    """Average Precision (AP@k) for a single query."""
    if not relevant_ids:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            hits += 1
            sum_prec += hits / float(idx)
    return sum_prec / float(len(relevant_ids))


def reciprocal_rank(ranked_ids: Sequence[int], relevant_ids: Set[int], k: int = 50) -> float:
    """Reciprocal Rank (1 / rank of first relevant document) for a single query."""
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / float(idx)
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[int], relevant_ids: Set[int], k: int = 10) -> float:
    """Binary-relevance nDCG@k."""
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_run(
    rankings: Dict[str, List[int]],
    qrels: Dict[str, Set[int]],
    ks: Tuple[int, ...] = (1, 3, 5, 10),
    map_k: int = 50,
) -> Dict[str, float]:
    """
    Compute aggregate IR metrics across all evaluated queries.

    Args:
        rankings: Mapping query_id -> ordered list of retrieved corpus doc_idx.
        qrels: Mapping query_id -> set of ground-truth relevant doc_idx.
    """
    valid_qids = [qid for qid, rel in qrels.items() if rel]
    n = len(valid_qids)
    if n == 0:
        return {}

    metrics: Dict[str, float] = {}
    for k in ks:
        metrics[f"P@{k}"] = sum(precision_at_k(rankings.get(q, []), qrels[q], k) for q in valid_qids) / n
        metrics[f"Recall@{k}"] = sum(recall_at_k(rankings.get(q, []), qrels[q], k) for q in valid_qids) / n
        metrics[f"nDCG@{k}"] = sum(ndcg_at_k(rankings.get(q, []), qrels[q], k) for q in valid_qids) / n

    metrics["Recall@50"] = sum(recall_at_k(rankings.get(q, []), qrels[q], 50) for q in valid_qids) / n
    metrics[f"MAP@{map_k}"] = sum(average_precision(rankings.get(q, []), qrels[q], map_k) for q in valid_qids) / n
    metrics["MRR"] = sum(reciprocal_rank(rankings.get(q, []), qrels[q], map_k) for q in valid_qids) / n
    metrics["num_queries"] = float(n)
    return {k: round(v, 4) if k != "num_queries" else int(v) for k, v in metrics.items()}


def compare_models_table(
    model_rankings: Dict[str, Dict[str, List[int]]],
    qrels: Dict[str, Set[int]],
) -> pd.DataFrame:
    """Return a clean summary DataFrame comparing multiple retrieval systems."""
    rows = []
    for model_name, rankings in model_rankings.items():
        res = evaluate_run(rankings, qrels)
        res["Model"] = model_name
        rows.append(res)
    df = pd.DataFrame(rows)
    cols = [
        "Model", "P@1", "P@5", "P@10",
        "Recall@5", "Recall@10", "Recall@50",
        "MAP@50", "MRR", "nDCG@5", "nDCG@10", "num_queries",
    ]
    existing = [c for c in cols if c in df.columns]
    return df[existing]


@dataclass
class MismatchCase:
    """Represents a concrete query where Dense retrieval outperformed BM25 due to vocabulary mismatch."""
    query_id: str
    query: str
    domain: str
    bm25_first_hit_rank: int
    dense_first_hit_rank: int
    lexical_overlap_ratio: float
    missing_query_terms: List[str]
    relevant_doc_snippet: str


def find_vocabulary_mismatch_cases(
    queries_meta: Sequence[Dict],
    bm25_rankings: Dict[str, List[int]],
    dense_rankings: Dict[str, List[int]],
    qrels: Dict[str, Set[int]],
    corpus_texts: Sequence[str],
    preprocessor,
    top_n: int = 8,
) -> List[MismatchCase]:
    """Identify queries where BM25 suffers from low lexical overlap while Dense ranks relevant pages high."""
    cases: List[MismatchCase] = []

    def first_hit(ranked: List[int], rel: Set[int]) -> Tuple[int, Optional[int]]:
        for idx, d in enumerate(ranked[:50], start=1):
            if d in rel:
                return idx, d
        return 999, None

    for qm in queries_meta:
        qid = qm["query_id"]
        rel = qrels.get(qid, set())
        if not rel or qid not in bm25_rankings or qid not in dense_rankings:
            continue
        r_bm25, _ = first_hit(bm25_rankings[qid], rel)
        r_dense, dense_first_doc = first_hit(dense_rankings[qid], rel)
        if r_dense <= 5 and r_bm25 > r_dense + 3:
            q_terms = set(preprocessor.preprocess(qm["query"]))
            if dense_first_doc is None:
                continue
            d_terms = set(preprocessor.preprocess(corpus_texts[dense_first_doc]))
            overlap = (len(q_terms & d_terms) / len(q_terms)) if q_terms else 0.0
            missing = sorted(q_terms - d_terms)
            cases.append(
                MismatchCase(
                    query_id=qid,
                    query=qm["query"],
                    domain=qm.get("domain", ""),
                    bm25_first_hit_rank=r_bm25,
                    dense_first_hit_rank=r_dense,
                    lexical_overlap_ratio=round(overlap, 3),
                    missing_query_terms=missing,
                    relevant_doc_snippet=corpus_texts[dense_first_doc][:350].replace("\n", " "),
                )
            )

    cases.sort(key=lambda c: (c.lexical_overlap_ratio, c.dense_first_hit_rank - c.bm25_first_hit_rank))
    return cases[:top_n]
