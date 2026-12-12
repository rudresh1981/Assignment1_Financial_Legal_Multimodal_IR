"""
End-to-End Execution Pipeline for Assignment 1:
Enterprise Knowledge Retrieval for Financial & Legal Intelligence.

Executes Phases 1 through 5 on MMDocIR Financial & Legal documents,
prints structured outputs, generates comparison charts & visual evidence,
and writes all quantitative results to `outputs/results_summary.json`.
"""

from __future__ import annotations

import gc
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.classical_ir import (
    BM25Retriever,
    BooleanRetriever,
    InvertedIndex,
    PhraseRetriever,
    PositionalIndex,
    TFIDFRetriever,
)
from src.data_loader import build_or_load_finlegal_benchmark, load_mmdocir_train_queries
from src.dense_ir import ColBERTLateInteraction, DenseBiEncoderRetriever
from src.evaluation import (
    compare_models_table,
    evaluate_run,
    find_vocabulary_mismatch_cases,
)
from src.multimodal_ir import MultimodalRetriever
from src.preprocessing import TextPreprocessor
from src.reranker import CrossEncoderReranker

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _format_snippet(text: str, max_len: int = 180) -> str:
    clean = " ".join(str(text or "").split())
    return clean[:max_len] + ("..." if len(clean) > max_len else "")


def main() -> None:
    t_start = time.time()
    print("=" * 80)
    print("FINANCIAL & LEGAL ENTERPRISE MULTIMODAL RETRIEVAL SYSTEM")
    print("=" * 80)

    # ------------------------------------------------------------------
    # 0. Dataset Loading (MMDocIR_Train_Dataset + MMDocIR Financial/Laws)
    # ------------------------------------------------------------------
    print("\n[0] Loading MMDocIR/MMDocIR_Train_Dataset (TAT-DQA & DUDE queries)...")
    train_df = load_mmdocir_train_queries(max_per_domain=300)
    print(f"    Loaded {len(train_df)} training query pairs across: {train_df['source_split'].value_counts().to_dict()}")

    print("[0] Building/Loading curated Financial & Legal Multimodal Corpus...")
    corpus_df, eval_queries = build_or_load_finlegal_benchmark(
        data_dir=DATA_DIR,
        max_pages=2200,
        seed=42,
    )
    corpus_texts: List[str] = corpus_df["text"].fillna("").tolist()
    qrels: Dict[str, Set[int]] = {
        q["query_id"]: set(q["relevant_doc_indices"]) for q in eval_queries
    }
    print(f"    Corpus pages: {len(corpus_df)} | Domains: {corpus_df['domain'].value_counts().to_dict()}")
    print(f"    Eval queries with ground-truth qrels: {len(eval_queries)}")

    # ------------------------------------------------------------------
    # PHASE 1: Classical IR
    # ------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("PHASE 1: CLASSICAL IR (Preprocessing, Indexing, Boolean, TF-IDF, BM25)")
    print("-" * 80)

    prep_stem = TextPreprocessor(remove_stopwords=True, norm_mode="stem")
    prep_lemma = TextPreprocessor(remove_stopwords=True, norm_mode="lemma")
    prep_phrase = TextPreprocessor(remove_stopwords=False, norm_mode="lemma")

    prep_stats = prep_stem.analyze_corpus(corpus_texts)
    print("Preprocessing Stats (Stemmed):", prep_stats)

    tokenized_stem = [prep_stem.preprocess(t) for t in corpus_texts]
    tokenized_phrase = [prep_phrase.preprocess(t) for t in corpus_texts]

    inv_index = InvertedIndex().build(tokenized_stem)
    pos_index = PositionalIndex().build(tokenized_phrase)
    print("Inverted Index Stats:", inv_index.stats())

    bool_ret = BooleanRetriever(inv_index, prep_stem)
    phrase_ret = PhraseRetriever(pos_index, prep_phrase)
    tfidf_ret = TFIDFRetriever(inv_index, prep_stem)
    bm25_ret = BM25Retriever(inv_index, prep_stem, k1=1.5, b=0.75)

    # Example queries from assignment + drafted financial/legal queries
    example_queries = [
        "quarterly revenue growth and operating margin guidance",
        "indemnification obligations and breach of contract remedies",
        "audit committee internal control compliance disclosures",
    ]
    boolean_queries = [
        "revenue AND margin AND (growth OR operating)",
        "(indemnification OR liability) AND breach AND NOT bankruptcy",
        "cash AND flows AND operating AND NOT preliminary",
    ]
    phrase_queries = [
        "consolidated statements of cash flows",
        "notes to consolidated financial statements",
        "board of directors",
    ]

    phase1_examples = {}
    for q in example_queries:
        bm25_hits = bm25_ret.search(q, top_k=5)
        tfidf_hits = tfidf_ret.search(q, top_k=5)
        phase1_examples[q] = {
            "bm25_top5": [
                {
                    "doc_idx": i,
                    "doc_name": corpus_df.iloc[i]["doc_name"],
                    "page": int(corpus_df.iloc[i]["passage_id"]),
                    "domain": corpus_df.iloc[i]["domain"],
                    "score": round(s, 4),
                    "snippet": _format_snippet(corpus_texts[i]),
                }
                for i, s in bm25_hits
            ],
            "tfidf_top5": [(i, round(s, 4)) for i, s in tfidf_hits],
        }
        print(f"\nQuery: '{q}'")
        for rank, item in enumerate(phase1_examples[q]["bm25_top5"][:3], 1):
            print(f"  BM25 #{rank} [{item['domain']}] {item['doc_name']} p.{item['page']} (score={item['score']}): {item['snippet'][:110]}")

    bool_examples = {}
    for bq in boolean_queries:
        hits = bool_ret.search(bq)
        bool_examples[bq] = {"count": len(hits), "sample_doc_indices": hits[:10]}
        print(f"Boolean '{bq}' -> {len(hits)} matching docs (first 5: {hits[:5]})")

    phrase_examples = {}
    for pq_str in phrase_queries:
        hits = phrase_ret.search(pq_str, max_slop=0, top_k=5)
        if not hits:
            # Also check slop=2 if exact match absent
            slop_hits = phrase_ret.search(pq_str, max_slop=2, top_k=5)
            phrase_examples[pq_str] = {"exact_hits": [], "slop2_hits": slop_hits}
        else:
            phrase_examples[pq_str] = {
                "exact_hits": [
                    {
                        "doc_idx": i,
                        "doc_name": corpus_df.iloc[i]["doc_name"],
                        "page": int(corpus_df.iloc[i]["passage_id"]),
                        "count": c,
                        "snippet": _format_snippet(corpus_texts[i]),
                    }
                    for i, c in hits
                ]
            }
        print(f"Phrase '\"{pq_str}\"' -> {len(hits)} top docs: {[(i, c) for i, c in hits[:3]]}")

    # Full evaluation rankings for TF-IDF & BM25
    tfidf_rankings: Dict[str, List[int]] = {}
    bm25_rankings: Dict[str, List[int]] = {}
    bm25_top50_with_scores: Dict[str, List] = {}
    for q in eval_queries:
        qid, qtxt = q["query_id"], q["query"]
        t_scores = np.array(tfidf_ret.score_all(qtxt))
        b_scores = np.array(bm25_ret.score_all(qtxt))
        tfidf_rankings[qid] = np.argsort(-t_scores)[:50].tolist()
        b_order = np.argsort(-b_scores)[:50]
        bm25_rankings[qid] = b_order.tolist()
        bm25_top50_with_scores[qid] = [(int(i), float(b_scores[i])) for i in b_order]

    # ------------------------------------------------------------------
    # PHASE 2: Dense Retrieval (SBERT/BGE Cosine & Dot-Product + ColBERT)
    # ------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("PHASE 2: DENSE RETRIEVAL (Bi-Encoder Cosine/Dot + ColBERT Late Interaction)")
    print("-" * 80)

    bge_ret = DenseBiEncoderRetriever(
        model_name="BAAI/bge-small-en-v1.5",
        query_instruction="Represent this sentence for searching relevant passages: ",
    )
    t0 = time.time()
    bge_ret.encode_corpus(corpus_texts, batch_size=64)
    print(f"Encoded {len(corpus_texts)} docs with BAAI/bge-small-en-v1.5 in {time.time()-t0:.1f}s")

    # Also encode with all-MiniLM-L6-v2 for comparison (unnormalized dot vs cosine)
    minilm_ret = DenseBiEncoderRetriever(model_name="sentence-transformers/all-MiniLM-L6-v2")
    minilm_ret.encode_corpus(corpus_texts, batch_size=64)

    # Batch-encode all eval queries for fast matrix scoring
    q_texts_list = [q["query"] for q in eval_queries]
    bge_q_raw, bge_q_norm = bge_ret.encode_queries(q_texts_list, batch_size=32)
    minilm_q_raw, minilm_q_norm = minilm_ret.encode_queries(q_texts_list, batch_size=32)

    bge_cos_mat = bge_q_norm @ bge_ret.doc_embeddings_norm.T
    bge_dot_mat = bge_q_raw @ bge_ret.doc_embeddings_raw.T
    minilm_cos_mat = minilm_q_norm @ minilm_ret.doc_embeddings_norm.T

    dense_cos_rankings: Dict[str, List[int]] = {}
    dense_dot_rankings: Dict[str, List[int]] = {}
    minilm_cos_rankings: Dict[str, List[int]] = {}
    dense_top50_with_scores: Dict[str, List] = {}

    for idx, q in enumerate(eval_queries):
        qid = q["query_id"]
        c_order = np.argsort(-bge_cos_mat[idx])[:50]
        d_order = np.argsort(-bge_dot_mat[idx])[:50]
        m_order = np.argsort(-minilm_cos_mat[idx])[:50]
        dense_cos_rankings[qid] = c_order.tolist()
        dense_dot_rankings[qid] = d_order.tolist()
        minilm_cos_rankings[qid] = m_order.tolist()
        dense_top50_with_scores[qid] = [(int(i), float(bge_cos_mat[idx, i])) for i in c_order]

    p5_query = "Find documents showing year-over-year net income trends with supporting financial chart evidence."
    _, p5_text_q_norm = bge_ret.encode_queries([p5_query])
    bge_doc_embs_norm = bge_ret.doc_embeddings_norm
    del minilm_ret, bge_ret

    # ColBERT-style Late Interaction over top-50 Dense candidates
    print("Running ColBERT-style MaxSim Late Interaction over top-50 Dense candidates...")
    colbert = ColBERTLateInteraction(model_name="sentence-transformers/all-MiniLM-L6-v2")
    t0 = time.time()
    colbert.encode_corpus(corpus_texts, batch_size=32)
    print(f"Encoded token-level matrices for {len(corpus_texts)} docs in {time.time()-t0:.1f}s")

    colbert_rankings: Dict[str, List[int]] = {}
    for q in eval_queries:
        qid = q["query_id"]
        cands = dense_cos_rankings[qid][:50]
        res = colbert.rerank_candidates(q["query"], cands, top_k=50)
        colbert_rankings[qid] = [d for d, _ in res]
    del colbert

    # ------------------------------------------------------------------
    # PHASE 3: Two-Stage Cross-Encoder Re-Ranking
    # ------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("PHASE 3: TWO-STAGE RETRIEVAL & CROSS-ENCODER RE-RANKING")
    print("-" * 80)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=384)
    rerank_case_studies = []

    t0 = time.time()
    rr_rankings, rr_comps = reranker.rerank_many(
        eval_queries,
        {"bm25": bm25_top50_with_scores, "dense": dense_top50_with_scores},
        corpus_texts,
        top_k=50,
        batch_size=64,
    )
    bm25_rerank_rankings = rr_rankings["bm25"]
    dense_rerank_rankings = rr_rankings["dense"]

    for q in eval_queries:
        qid, qtxt = q["query_id"], q["query"]
        rel_set = qrels[qid]
        for row in rr_comps["bm25"][qid]:
            if row.doc_idx in rel_set and row.rank_delta >= 5 and len(rerank_case_studies) < 5:
                rerank_case_studies.append(
                    {
                        "query_id": qid,
                        "query": qtxt,
                        "doc_idx": row.doc_idx,
                        "doc_name": corpus_df.iloc[row.doc_idx]["doc_name"],
                        "page": int(corpus_df.iloc[row.doc_idx]["passage_id"]),
                        "bm25_rank": row.stage1_rank,
                        "rerank_rank": row.rerank_rank,
                        "rank_delta": row.rank_delta,
                        "ce_score": round(row.rerank_score, 4),
                    }
                )
                break
    print(f"Cross-Encoder re-ranking completed across {len(eval_queries)} queries in {time.time()-t0:.1f}s")
    del reranker
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 4: Evaluation & Vocabulary Mismatch Analysis
    # ------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("PHASE 4: EVALUATION & ANALYSIS")
    print("-" * 80)

    model_rankings = {
        "TF-IDF (Cosine)": tfidf_rankings,
        "BM25 (Okapi)": bm25_rankings,
        "Dense (MiniLM Cosine)": minilm_cos_rankings,
        "Dense (BGE-small Cosine)": dense_cos_rankings,
        "Dense (BGE-small Dot)": dense_dot_rankings,
        "ColBERT (MaxSim Late Int.)": colbert_rankings,
        "BM25 + CrossEncoder": bm25_rerank_rankings,
        "Dense + CrossEncoder": dense_rerank_rankings,
    }
    metrics_df = compare_models_table(model_rankings, qrels)
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(OUTPUT_DIR / "metrics_table.csv", index=False)

    # Breakdown by Domain (Financial report vs Laws)
    fin_qrels = {q["query_id"]: set(q["relevant_doc_indices"]) for q in eval_queries if q["domain"] == "Financial report"}
    law_qrels = {q["query_id"]: set(q["relevant_doc_indices"]) for q in eval_queries if q["domain"] == "Laws"}
    fin_df = compare_models_table(model_rankings, fin_qrels)
    law_df = compare_models_table(model_rankings, law_qrels)

    mismatch_cases = find_vocabulary_mismatch_cases(
        eval_queries, bm25_rankings, dense_cos_rankings, qrels, corpus_texts, prep_stem, top_n=6
    )
    print(f"\nIdentified {len(mismatch_cases)} concrete Vocabulary Mismatch cases:")
    for mc in mismatch_cases[:3]:
        print(
            f"  [{mc.domain}] '{mc.query}' | BM25 rank={mc.bm25_first_hit_rank} vs Dense rank={mc.dense_first_hit_rank} "
            f"| overlap={mc.lexical_overlap_ratio} | missing={mc.missing_query_terms}"
        )

    # ------------------------------------------------------------------
    # PHASE 5: Multimodal Extension (Text + Page Image CLIP + Fusion)
    # ------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("PHASE 5: MULTIMODAL EXTENSION (CLIP Image + Text Early & Late Fusion)")
    print("-" * 80)

    mm_ret = MultimodalRetriever(clip_model_name="openai/clip-vit-base-patch32")
    t0 = time.time()
    mm_ret.encode_images(corpus_df["image_binary"].tolist(), batch_size=32)
    mm_ret.attach_text_embeddings(bge_doc_embs_norm)
    print(f"Encoded {len(corpus_df)} page renders with CLIP ViT-B/32 in {time.time()-t0:.1f}s")

    # Evaluate Multimodal vs Text-Only on ALL queries and on Visual/Chart/Table subset
    visual_tags = ("Chart", "Table", "Figure", "multimodal-f", "multimodal-t")
    visual_qids = {
        q["query_id"]
        for q in eval_queries
        if any(tag in q.get("evidence_type", "") for tag in visual_tags)
    }
    visual_qrels = {qid: qrels[qid] for qid in visual_qids if qid in qrels}

    clip_only_rankings: Dict[str, List[int]] = {}
    late_fusion_rankings: Dict[str, List[int]] = {}
    early_fusion_rankings: Dict[str, List[int]] = {}

    clip_q_embs = mm_ret.encode_clip_queries(q_texts_list, batch_size=32)
    clip_sim_mat = clip_q_embs @ mm_ret.image_embeddings.T  # [Q, N]

    # Early fusion joint normalized matrix
    alpha = 0.70
    w_t, w_i = np.sqrt(alpha), np.sqrt(1.0 - alpha)
    d_joint = np.concatenate([w_t * mm_ret.text_embeddings, w_i * mm_ret.image_embeddings], axis=1)
    d_joint /= np.linalg.norm(d_joint, axis=1, keepdims=True)
    q_joint = np.concatenate([w_t * bge_q_norm, w_i * clip_q_embs], axis=1)
    q_joint /= np.linalg.norm(q_joint, axis=1, keepdims=True)
    early_sim_mat = q_joint @ d_joint.T

    for idx, q in enumerate(eval_queries):
        qid = q["query_id"]
        c_scores = clip_sim_mat[idx]
        t_scores = bge_cos_mat[idx]
        t_norm = (t_scores - t_scores.min()) / max(1e-9, float(t_scores.max() - t_scores.min()))
        c_norm = (c_scores - c_scores.min()) / max(1e-9, float(c_scores.max() - c_scores.min()))
        l_scores = alpha * t_norm + (1.0 - alpha) * c_norm

        clip_only_rankings[qid] = np.argsort(-c_scores)[:50].tolist()
        late_fusion_rankings[qid] = np.argsort(-l_scores)[:50].tolist()
        early_fusion_rankings[qid] = np.argsort(-early_sim_mat[idx])[:50].tolist()

    mm_models = {
        "Text-Only (BM25)": bm25_rankings,
        "Text-Only (BGE Dense)": dense_cos_rankings,
        "Image-Only (CLIP ViT-B/32)": clip_only_rankings,
        "Early Fusion (BGE+CLIP)": early_fusion_rankings,
        "Late Fusion (BGE+CLIP)": late_fusion_rankings,
    }
    mm_all_df = compare_models_table(mm_models, qrels)
    mm_vis_df = compare_models_table(mm_models, visual_qrels)
    print("\nMultimodal Evaluation (Visual/Chart/Table Subset, n={}):".format(len(visual_qrels)))
    print(mm_vis_df.to_string(index=False))

    # Assignment Phase 5 Required Query
    p5_text_scores = (bge_doc_embs_norm @ p5_text_q_norm[0]).astype(np.float32)
    p5_late = mm_ret.search_late_fusion(p5_query, p5_text_scores, alpha=0.60, top_k=5)
    p5_early = mm_ret.search_early_fusion(p5_query, p5_text_q_norm[0], alpha=0.60, top_k=5)

    p5_results = []
    print(f"\nPhase 5 Multimodal Query: '{p5_query}'")
    for rank, (d_idx, fused_s, t_s, i_s) in enumerate(p5_late, 1):
        row = corpus_df.iloc[d_idx]
        p5_results.append(
            {
                "rank": rank,
                "doc_idx": d_idx,
                "doc_name": row["doc_name"],
                "page": int(row["passage_id"]),
                "domain": row["domain"],
                "fused_score": round(fused_s, 4),
                "text_score_norm": round(t_s, 4),
                "image_score_norm": round(i_s, 4),
                "snippet": _format_snippet(corpus_texts[d_idx], 220),
            }
        )
        print(
            f"  #{rank} {row['doc_name']} p.{int(row['passage_id'])} [{row['domain']}] "
            f"fused={fused_s:.3f} (text={t_s:.3f}, img={i_s:.3f})"
        )

    # Save visual plots
    _generate_plots(metrics_df, mm_vis_df, corpus_df, p5_late, p5_query)

    # Save full structured JSON results
    summary = {
        "corpus_size": len(corpus_df),
        "domain_counts": corpus_df["domain"].value_counts().to_dict(),
        "num_eval_queries": len(eval_queries),
        "num_visual_queries": len(visual_qrels),
        "preprocessing_stats": prep_stats.__dict__,
        "inverted_index_stats": inv_index.stats(),
        "phase1_examples": phase1_examples,
        "boolean_examples": bool_examples,
        "phrase_examples": phrase_examples,
        "rerank_case_studies": rerank_case_studies,
        "metrics_overall": metrics_df.to_dict(orient="records"),
        "metrics_financial": fin_df.to_dict(orient="records"),
        "metrics_laws": law_df.to_dict(orient="records"),
        "vocabulary_mismatch_cases": [mc.__dict__ for mc in mismatch_cases],
        "multimodal_overall": mm_all_df.to_dict(orient="records"),
        "multimodal_visual_subset": mm_vis_df.to_dict(orient="records"),
        "phase5_query": p5_query,
        "phase5_late_fusion_top5": p5_results,
        "phase5_early_fusion_top5": [
            {
                "doc_idx": i,
                "doc_name": corpus_df.iloc[i]["doc_name"],
                "page": int(corpus_df.iloc[i]["passage_id"]),
                "score": round(s, 4),
            }
            for i, s in p5_early
        ],
        "elapsed_seconds": round(time.time() - t_start, 2),
    }
    with open(OUTPUT_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll outputs saved to {OUTPUT_DIR} in {time.time()-t_start:.1f}s")


def _generate_plots(
    metrics_df: pd.DataFrame,
    mm_vis_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    p5_late: List,
    p5_query: str,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Main Retrieval Benchmark Comparison
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_cols = ["MAP@50", "MRR", "nDCG@10", "Recall@10"]
    df_plot = metrics_df.set_index("Model")[plot_cols]
    df_plot.plot(kind="bar", ax=ax, width=0.78, colormap="viridis")
    ax.set_title("Phase 1-4 Retrieval Performance Comparison (Financial & Legal Corpus)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, min(1.0, float(df_plot.max().max()) * 1.2))
    ax.legend(loc="upper left", ncol=4, frameon=True)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=180)
    plt.close(fig)

    # 2. Multimodal Fusion Comparison on Visual/Chart/Table Queries
    fig, ax = plt.subplots(figsize=(9.5, 5))
    mm_plot = mm_vis_df.set_index("Model")[["MAP@50", "MRR", "nDCG@10", "Recall@10"]]
    mm_plot.plot(kind="bar", ax=ax, width=0.75, colormap="plasma")
    ax.set_title("Phase 5 Multimodal Retrieval on Visual (Chart / Table / Figure) Queries", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, min(1.0, float(mm_plot.max().max()) * 1.25))
    ax.legend(loc="upper left", ncol=4, frameon=True)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "multimodal_fusion_comparison.png", dpi=180)
    plt.close(fig)

    # 3. Top-3 Visual Evidence Pages for Phase 5 Multimodal Query
    top3 = p5_late[:3]
    fig, axes = plt.subplots(1, len(top3), figsize=(14, 5.2))
    if len(top3) == 1:
        axes = [axes]
    for ax, (d_idx, fused_s, t_s, i_s) in zip(axes, top3):
        row = corpus_df.iloc[d_idx]
        img = Image.open(io.BytesIO(row["image_binary"])).convert("RGB")
        ax.imshow(img)
        ax.set_title(
            f"{row['doc_name'][:24]}\nPage {int(row['passage_id'])} | Fused={fused_s:.3f} (T={t_s:.2f}, V={i_s:.2f})",
            fontsize=9.5,
        )
        ax.axis("off")
    fig.suptitle(f"Phase 5 Top-3 Visual Evidence: \"{p5_query}\"", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "phase5_visual_evidence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
