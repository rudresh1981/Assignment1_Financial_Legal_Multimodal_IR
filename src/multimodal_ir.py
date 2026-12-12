"""
Phase 5: Multimodal Extension (Text + Document Page Images).

Implements:
- Modality-specific encoders:
  * Text encoder: Sentence-BERT / BGE dense embeddings (or BM25)
  * Vision/Multimodal encoder: CLIP (openai/clip-vit-base-patch32) over page renders
    (tables, earnings charts, scanned financial & legal documents)
- Late Fusion:
  * Normalizes per-modality scores and combines:
      S_late(q, d) = alpha * S_text(q, d) + (1 - alpha) * S_image(q, d)
- Early Fusion:
  * Projects and concatenates L2-normalized modality embeddings into one joint vector:
      e_joint(d) = normalize([sqrt(alpha) * e_text(d); sqrt(1 - alpha) * e_image(d)])
      q_joint(q) = normalize([sqrt(alpha) * q_text(q); sqrt(1 - alpha) * q_clip_text(q)])
    allowing single-index ANN / dot-product multimodal retrieval.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class MultimodalRetriever:
    """CLIP + Text Dense Early-Fusion and Late-Fusion Multimodal Document Retriever."""

    def __init__(
        self,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
    ) -> None:
        self.clip_model_name = clip_model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.clip_model = CLIPModel.from_pretrained(clip_model_name).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        self.clip_model.eval()

        self.image_embeddings: Optional[np.ndarray] = None  # [N, D_clip], L2-normalized
        self.text_embeddings: Optional[np.ndarray] = None   # [N, D_text], L2-normalized

    @torch.no_grad()
    def encode_images(self, image_bytes_list: Sequence[bytes], batch_size: int = 32) -> np.ndarray:
        """Encode document page images (charts, tables, scanned pages) with CLIP vision tower."""
        embs: List[np.ndarray] = []
        for start in range(0, len(image_bytes_list), batch_size):
            batch_bytes = image_bytes_list[start : start + batch_size]
            pil_images = []
            for b in batch_bytes:
                img = Image.open(io.BytesIO(b)).convert("RGB")
                pil_images.append(img)
            inputs = self.clip_processor(images=pil_images, return_tensors="pt").to(self.device)
            feats = self.clip_model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
            feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
            embs.append(feats.detach().cpu().numpy().astype(np.float32))
        self.image_embeddings = np.vstack(embs)
        return self.image_embeddings

    @torch.no_grad()
    def encode_clip_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode natural-language queries into the CLIP vision-language space."""
        embs: List[np.ndarray] = []
        for start in range(0, len(queries), batch_size):
            batch_q = list(queries[start : start + batch_size])
            inputs = self.clip_processor(
                text=batch_q,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)
            feats = self.clip_model.get_text_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
            feats = torch.nn.functional.normalize(feats, p=2, dim=-1)
            embs.append(feats.detach().cpu().numpy().astype(np.float32))
        return np.vstack(embs)

    def attach_text_embeddings(self, text_doc_embs_norm: np.ndarray) -> None:
        """Attach precomputed L2-normalized text embeddings [N, D_text] from Phase 2."""
        self.text_embeddings = text_doc_embs_norm.astype(np.float32)

    @staticmethod
    def _minmax_norm(scores: np.ndarray) -> np.ndarray:
        s_min, s_max = float(scores.min()), float(scores.max())
        if s_max - s_min < 1e-9:
            return np.zeros_like(scores)
        return (scores - s_min) / (s_max - s_min)

    def score_image_only(self, query: str) -> np.ndarray:
        """CLIP text-to-image cosine similarity across all document page renders."""
        if self.image_embeddings is None:
            raise RuntimeError("Call encode_images() first.")
        q_clip = self.encode_clip_queries([query])[0]
        return (self.image_embeddings @ q_clip).astype(np.float32)

    def search_image_only(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Top-k pages retrieved purely via CLIP visual similarity."""
        scores = self.score_image_only(query)
        idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in idx]

    def search_late_fusion(
        self,
        query: str,
        text_scores: np.ndarray,
        alpha: float = 0.65,
        top_k: int = 10,
    ) -> List[Tuple[int, float, float, float]]:
        """
        Late Fusion combining normalized text and visual similarity scores.

        Returns list of (doc_idx, fused_score, norm_text_score, norm_image_score).
        """
        img_scores = self.score_image_only(query)
        t_norm = self._minmax_norm(text_scores.astype(np.float32))
        i_norm = self._minmax_norm(img_scores)
        fused = alpha * t_norm + (1.0 - alpha) * i_norm
        top_idx = np.argsort(-fused)[:top_k]
        return [
            (int(i), float(fused[i]), float(t_norm[i]), float(i_norm[i]))
            for i in top_idx
        ]

    def search_early_fusion(
        self,
        query: str,
        text_query_emb_norm: np.ndarray,
        alpha: float = 0.65,
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """
        Early Fusion via weighted concatenation of L2-normalized modality vectors:
            d_joint = [sqrt(alpha) * d_text ; sqrt(1-alpha) * d_image]
            q_joint = [sqrt(alpha) * q_text ; sqrt(1-alpha) * q_clip]
        Dot product in the joint space equals alpha*(d_text.q_text) + (1-alpha)*(d_image.q_clip).
        """
        if self.image_embeddings is None or self.text_embeddings is None:
            raise RuntimeError("Need both image_embeddings and text_embeddings.")
        q_clip = self.encode_clip_queries([query])[0]
        w_t = float(np.sqrt(alpha))
        w_i = float(np.sqrt(1.0 - alpha))

        d_joint = np.concatenate([w_t * self.text_embeddings, w_i * self.image_embeddings], axis=1)
        q_joint = np.concatenate([w_t * text_query_emb_norm.astype(np.float32), w_i * q_clip], axis=0)
        # Re-normalize joint vectors
        d_norms = np.linalg.norm(d_joint, axis=1, keepdims=True)
        d_joint = d_joint / np.where(d_norms == 0, 1.0, d_norms)
        q_norm = np.linalg.norm(q_joint)
        if q_norm > 0:
            q_joint = q_joint / q_norm

        scores = (d_joint @ q_joint).astype(np.float32)
        top_idx = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in top_idx]
