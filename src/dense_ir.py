"""
Phase 2: Dense Retrieval & ColBERT-style Late Interaction.

Implements:
- DenseBiEncoderRetriever: Sentence-BERT / BGE / DPR-compatible bi-encoder
  supporting both cosine similarity (L2-normalized) and dot-product scoring.
- ColBERTLateInteraction: Token-level contextual embedding late-interaction
  scorer using MaxSim:
      score(Q, D) = sum_{i in Q} max_{j in D} (q_i^T d_j)
  where q_i and d_j are L2-normalized token embeddings from a Transformer encoder.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

SimilarityMetric = Literal["cosine", "dot"]


class DenseBiEncoderRetriever:
    """Dense passage retriever supporting Sentence-BERT / BGE models and cosine or dot-product scoring."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: Optional[str] = None,
        query_instruction: str = "",
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.query_instruction = query_instruction
        self.model = SentenceTransformer(model_name, device=self.device)
        self.doc_embeddings_raw: Optional[np.ndarray] = None
        self.doc_embeddings_norm: Optional[np.ndarray] = None

    def encode_corpus(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Encode corpus passages into raw and L2-normalized dense vectors."""
        raw = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self.doc_embeddings_raw = raw
        self.doc_embeddings_norm = raw / norms
        return self.doc_embeddings_norm

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """Encode queries into (raw, L2-normalized) vectors."""
        formatted = [f"{self.query_instruction}{q}" if self.query_instruction else q for q in queries]
        raw = self.model.encode(
            formatted,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return raw, raw / norms

    def score_all(self, query: str, metric: SimilarityMetric = "cosine") -> np.ndarray:
        """Return dense similarity scores against all indexed documents."""
        if self.doc_embeddings_raw is None or self.doc_embeddings_norm is None:
            raise RuntimeError("Corpus has not been encoded yet. Call encode_corpus() first.")
        q_raw, q_norm = self.encode_queries([query])
        if metric == "cosine":
            return (self.doc_embeddings_norm @ q_norm[0]).astype(np.float32)
        if metric == "dot":
            return (self.doc_embeddings_raw @ q_raw[0]).astype(np.float32)
        raise ValueError(f"Unsupported metric: {metric}")

    def search(
        self,
        query: str,
        top_k: int = 10,
        metric: SimilarityMetric = "cosine",
    ) -> List[Tuple[int, float]]:
        """Retrieve top-k (doc_idx, score) pairs using cosine or dot-product similarity."""
        scores = self.score_all(query, metric=metric)
        top_indices = np.argsort(-scores)[:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]


class ColBERTLateInteraction:
    """
    ColBERT-style Late Interaction Retriever (MaxSim over token embeddings).

    For efficiency on large corpora, supports either scoring a candidate set
    (e.g. top-100 from Stage-1 BM25/Dense) or pre-encoding token matrices for the corpus.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        max_doc_tokens: int = 192,
        max_query_tokens: int = 48,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_doc_tokens = max_doc_tokens
        self.max_query_tokens = max_query_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name).to(self.device)
        self.encoder.eval()
        self.doc_token_embs: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def _encode_tokens(self, texts: Sequence[str], max_length: int, batch_size: int = 32) -> List[torch.Tensor]:
        """Encode texts into lists of L2-normalized non-padding token embedding tensors [T_i, D]."""
        all_embs: List[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self.encoder(**enc).last_hidden_state  # [B, L, D]
            out = torch.nn.functional.normalize(out, p=2, dim=-1)
            mask = enc["attention_mask"].bool()
            for i in range(out.size(0)):
                # Keep non-padding tokens; float16 on CPU/GPU keeps memory light
                tok_vecs = out[i][mask[i]].detach().cpu().to(torch.float16)
                all_embs.append(tok_vecs)
        return all_embs

    def encode_corpus(self, texts: Sequence[str], batch_size: int = 32) -> None:
        """Precompute token-level embeddings for all documents in the corpus."""
        self.doc_token_embs = self._encode_tokens(texts, max_length=self.max_doc_tokens, batch_size=batch_size)

    def maxsim_score(self, q_tokens: torch.Tensor, d_tokens: torch.Tensor) -> float:
        """Compute ColBERT MaxSim: sum_i max_j (q_i . d_j)."""
        sim_matrix = torch.matmul(q_tokens.float(), d_tokens.float().T)  # [Tq, Td]
        max_per_q, _ = sim_matrix.max(dim=1)
        return float(max_per_q.sum().item())

    def rerank_candidates(
        self,
        query: str,
        candidate_indices: Sequence[int],
        texts: Optional[Sequence[str]] = None,
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Score candidate document indices with ColBERT MaxSim."""
        q_emb = self._encode_tokens([query], max_length=self.max_query_tokens, batch_size=1)[0]
        scored: List[Tuple[int, float]] = []

        if self.doc_token_embs is not None:
            for idx in candidate_indices:
                score = self.maxsim_score(q_emb, self.doc_token_embs[idx])
                scored.append((int(idx), score))
        else:
            if texts is None:
                raise ValueError("Provide `texts` or call `encode_corpus()` first.")
            cand_texts = [texts[idx] for idx in candidate_indices]
            d_embs = self._encode_tokens(cand_texts, max_length=self.max_doc_tokens, batch_size=32)
            for idx, d_emb in zip(candidate_indices, d_embs):
                scored.append((int(idx), self.maxsim_score(q_emb, d_emb)))

        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Full-corpus ColBERT MaxSim retrieval."""
        if self.doc_token_embs is None:
            raise RuntimeError("Call `encode_corpus()` before full-corpus search.")
        q_emb = self._encode_tokens([query], max_length=self.max_query_tokens, batch_size=1)[0]
        q_gpu = q_emb.to(self.device).float()
        scores: List[Tuple[int, float]] = []
        for idx, d_emb in enumerate(self.doc_token_embs):
            d_gpu = d_emb.to(self.device).float()
            sim = torch.matmul(q_gpu, d_gpu.T)
            score = float(sim.max(dim=1).values.sum().item())
            scores.append((idx, score))
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]
