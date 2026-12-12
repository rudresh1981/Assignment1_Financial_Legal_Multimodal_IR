"""
Phase 3: Two-Stage Retrieval & Cross-Encoder Re-Ranking Pipeline.

Stage 1: Fast candidate generation (top-N, default N=50) via BM25 or Dense retriever.
Stage 2: High-precision Cross-Encoder joint query-document scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sentence_transformers import CrossEncoder


@dataclass
class RerankComparisonRow:
    """Tracks rank shift of a single document before vs after cross-encoder reranking."""
    doc_idx: int
    stage1_rank: int
    stage1_score: float
    rerank_rank: int
    rerank_score: float
    rank_delta: int  # positive means promoted upward after reranking


class CrossEncoderReranker:
    """Two-stage retrieve-and-rerank wrapper using a HuggingFace Cross-Encoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
        max_length: int = 384,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(model_name, max_length=max_length, device=self.device)

    def rerank(
        self,
        query: str,
        stage1_results: Sequence[Tuple[int, float]],
        corpus_texts: Sequence[str],
        top_k: int = 10,
        batch_size: int = 64,
    ) -> Tuple[List[Tuple[int, float]], List[RerankComparisonRow]]:
        """
        Re-rank Stage-1 (doc_idx, score) candidates with the Cross-Encoder.

        Returns:
            reranked: top_k list of (doc_idx, cross_encoder_score)
            comparison: detailed before-vs-after rank movement table for all Stage-1 candidates
        """
        if not stage1_results:
            return [], []

        pairs = [(query, corpus_texts[doc_idx][:1800]) for doc_idx, _ in stage1_results]
        ce_scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        ce_scores = np.asarray(ce_scores, dtype=np.float32)

        return self._build_ranked_output(stage1_results, ce_scores, top_k=top_k)

    @staticmethod
    def _build_ranked_output(
        stage1_results: Sequence[Tuple[int, float]],
        ce_scores: Sequence[float],
        top_k: int = 50,
    ) -> Tuple[List[Tuple[int, float]], List[RerankComparisonRow]]:
        indexed = [
            (doc_idx, stage1_rank + 1, float(s1_score), float(ce_score))
            for stage1_rank, ((doc_idx, s1_score), ce_score) in enumerate(zip(stage1_results, ce_scores))
        ]
        indexed.sort(key=lambda x: -x[3])

        comparison: List[RerankComparisonRow] = []
        reranked: List[Tuple[int, float]] = []
        for new_rank_0, (doc_idx, s1_rank, s1_score, ce_score) in enumerate(indexed):
            new_rank = new_rank_0 + 1
            comparison.append(
                RerankComparisonRow(
                    doc_idx=doc_idx,
                    stage1_rank=s1_rank,
                    stage1_score=s1_score,
                    rerank_rank=new_rank,
                    rerank_score=ce_score,
                    rank_delta=s1_rank - new_rank,
                )
            )
            reranked.append((doc_idx, ce_score))

        return reranked[:top_k], comparison

    def rerank_many(
        self,
        queries: Sequence[Dict],
        stage1_runs: Dict[str, Dict[str, List[Tuple[int, float]]]],
        corpus_texts: Sequence[str],
        top_k: int = 50,
        batch_size: int = 64,
    ) -> Tuple[Dict[str, Dict[str, List[int]]], Dict[str, Dict[str, List[RerankComparisonRow]]]]:
        """
        Batch-rerank multiple Stage-1 runs (e.g. BM25 & Dense) across all queries,
        deduplicating (query_id, doc_idx) pairs so shared candidates are scored once.
        """
        unique_pairs_keys: List[Tuple[str, int]] = []
        seen = set()
        q_text_map = {q["query_id"]: q["query"] for q in queries}

        for run_dict in stage1_runs.values():
            for q in queries:
                qid = q["query_id"]
                for doc_idx, _ in run_dict.get(qid, []):
                    key = (qid, doc_idx)
                    if key not in seen:
                        seen.add(key)
                        unique_pairs_keys.append(key)

        pairs = [(q_text_map[qid], corpus_texts[doc_idx][:1800]) for qid, doc_idx in unique_pairs_keys]
        scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        score_map = {key: float(sc) for key, sc in zip(unique_pairs_keys, scores)}

        out_rankings: Dict[str, Dict[str, List[int]]] = {}
        out_comparisons: Dict[str, Dict[str, List[RerankComparisonRow]]] = {}
        for run_name, run_dict in stage1_runs.items():
            out_rankings[run_name] = {}
            out_comparisons[run_name] = {}
            for q in queries:
                qid = q["query_id"]
                cands = run_dict.get(qid, [])
                ce_scores = [score_map[(qid, d)] for d, _ in cands]
                rr, comp = self._build_ranked_output(cands, ce_scores, top_k=top_k)
                out_rankings[run_name][qid] = [d for d, _ in rr]
                out_comparisons[run_name][qid] = comp

        return out_rankings, out_comparisons
