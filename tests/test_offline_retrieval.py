"""Offline tests for dense, reranking, and multimodal retrieval components."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

import numpy as np
import torch

from src.dense_ir import ColBERTLateInteraction, DenseBiEncoderRetriever
from src.multimodal_ir import MultimodalRetriever
from src.reranker import CrossEncoderReranker


class TestOfflineRetrieval(unittest.TestCase):
    def test_dense_cosine_and_dot_ranking(self) -> None:
        retriever = DenseBiEncoderRetriever.__new__(DenseBiEncoderRetriever)
        retriever.doc_embeddings_raw = np.array([[0.0, 2.0], [3.0, 0.0]], dtype=np.float32)
        retriever.doc_embeddings_norm = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        retriever.encode_queries = Mock(
            return_value=(
                np.array([[1.0, 0.0]], dtype=np.float32),
                np.array([[1.0, 0.0]], dtype=np.float32),
            )
        )

        self.assertEqual(retriever.search("query", metric="cosine")[0][0], 1)
        self.assertEqual(retriever.search("query", metric="dot")[0][0], 1)

    def test_colbert_maxsim_uses_best_document_token_per_query_token(self) -> None:
        retriever = ColBERTLateInteraction.__new__(ColBERTLateInteraction)
        query_tokens = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        document_tokens = torch.tensor([[0.9, 0.1], [0.1, 0.9], [-1.0, 0.0]])

        self.assertAlmostEqual(retriever.maxsim_score(query_tokens, document_tokens), 1.8)

    def test_reranker_comparison_tracks_promotions(self) -> None:
        ranked, comparison = CrossEncoderReranker._build_ranked_output(
            [(10, 0.9), (20, 0.8)], [0.1, 0.7], top_k=2
        )

        self.assertEqual([doc_id for doc_id, _ in ranked], [20, 10])
        self.assertEqual(comparison[0].rank_delta, 1)

    def test_early_fusion_ranks_aligned_text_and_image_evidence(self) -> None:
        retriever = MultimodalRetriever.__new__(MultimodalRetriever)
        retriever.image_embeddings = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        retriever.text_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        retriever.encode_clip_queries = Mock(return_value=np.array([[0.0, 1.0]], dtype=np.float32))

        results = retriever.search_early_fusion(
            "query", np.array([1.0, 0.0], dtype=np.float32), alpha=0.5, top_k=2
        )

        self.assertEqual(results[0][0], 0)
        self.assertGreater(results[0][1], results[1][1])

    def test_late_fusion_combines_text_and_image_scores(self) -> None:
        retriever = MultimodalRetriever.__new__(MultimodalRetriever)
        retriever.score_image_only = Mock(return_value=np.array([0.0, 1.0], dtype=np.float32))

        results = retriever.search_late_fusion(
            "query", np.array([0.4, 0.6], dtype=np.float32), alpha=0.5, top_k=2
        )

        self.assertEqual(results[0][0], 1)


if __name__ == "__main__":
    unittest.main()
