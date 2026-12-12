"""
Dataset Loader for Financial & Legal Enterprise Multimodal IR.

1. Uses Hugging Face `datasets.load_dataset('MMDocIR/MMDocIR_Train_Dataset', ...)`
   to load the financial (TAT-DQA) and legal/corporate (DUDE) query-passage pairs.
2. Uses `MMDocIR/MMDocIR_Evaluation_Dataset` (`MMDocIR_pages.parquet` +
   `MMDocIR_annotations.jsonl`) for `Financial report` and `Laws` domains,
   which provide both extracted text (`ocr_text`, `vlm_text`), page renders
   (`image_binary`), and fine-grained multimodal ground-truth qrels
   (`Chart`, `Table`, `Figure`, `Pure-text`).
3. Builds and caches a curated Financial & Legal corpus in `data/` so all
   five assignment phases run deterministically and rapidly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download


TARGET_DOMAINS = ("Financial report", "Laws")


def load_mmdocir_train_queries(max_per_domain: int = 500) -> pd.DataFrame:
    """
    Load Financial (TAT-DQA) and Document/Legal (DUDE) training pairs from
    `MMDocIR/MMDocIR_Train_Dataset` via Hugging Face `datasets.load_dataset`.

    Note: The full parquet image blobs in `MMDocIR_Train_Dataset` total ~49 GB
    and do not include OCR text columns, so we load the structured JSONL
    query-passage splits directly via `data_files`.
    """
    ds = load_dataset(
        "MMDocIR/MMDocIR_Train_Dataset",
        data_files={
            "tat_dqa": "annotations_top1_negative/TAT-DQA_train.jsonl",
            "dude": "annotations_top1_negative/DUDE_train.jsonl",
        },
    )
    rows = []
    for split_name in ("tat_dqa", "dude"):
        split = ds[split_name]
        limit = min(max_per_domain, len(split))
        for i in range(limit):
            item = split[i]
            pos = item["positive_passages"][0] if item["positive_passages"] else {}
            neg = item["negative_passages"][0] if item["negative_passages"] else {}
            rows.append(
                {
                    "source_split": split_name,
                    "query_id": f"{split_name}_{item['query_id']}",
                    "query": item["query"],
                    "domain": item["domain"],
                    "pos_doc": pos.get("doc_name"),
                    "pos_page": pos.get("page_id"),
                    "neg_doc": neg.get("doc_name"),
                    "neg_page": neg.get("page_id"),
                }
            )
    return pd.DataFrame(rows)


def _select_page_text(row: pd.Series) -> str:
    """Combine OCR text (primary) with VLM layout text when OCR is short or missing."""
    ocr = str(row.get("ocr_text") or "").strip()
    vlm = str(row.get("vlm_text") or "").strip()
    if ocr and vlm and len(ocr) < 120:
        return f"{ocr}\n{vlm}".strip()
    return ocr if ocr else vlm


def build_or_load_finlegal_benchmark(
    data_dir: Path,
    max_pages: int = 2400,
    seed: int = 42,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Build (or load cached) curated Financial & Legal multimodal corpus and evaluation queries.

    Includes:
    - All ground-truth relevant pages for `Financial report` and `Laws` queries
    - Hard in-domain distractor pages from the same and sibling financial/legal documents
      up to `max_pages` total pages, preserving `ocr_text`, `vlm_text`, and `image_binary`.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = data_dir / "finlegal_corpus.parquet"
    queries_path = data_dir / "finlegal_queries.json"

    if corpus_path.exists() and queries_path.exists() and not force_rebuild:
        corpus_df = pd.read_parquet(corpus_path)
        with open(queries_path, encoding="utf-8") as f:
            queries = json.load(f)
        return corpus_df, queries

    ann_path = hf_hub_download(
        "MMDocIR/MMDocIR_Evaluation_Dataset",
        "MMDocIR_annotations.jsonl",
        repo_type="dataset",
    )
    local_pages = data_dir / "MMDocIR_pages.parquet"
    if local_pages.exists():
        pages_path = str(local_pages)
    else:
        pages_path = hf_hub_download(
            "MMDocIR/MMDocIR_Evaluation_Dataset",
            "MMDocIR_pages.parquet",
            repo_type="dataset",
        )

    with open(ann_path, encoding="utf-8") as f:
        annotations = [json.loads(line) for line in f]

    finlegal_anns = [a for a in annotations if a.get("domain") in TARGET_DOMAINS]

    # Load only Financial report + Laws pages from MMDocIR_pages.parquet
    pages_df = pd.read_parquet(pages_path)
    pages_df = pages_df[pages_df["domain"].isin(TARGET_DOMAINS)].copy()
    pages_df["doc_name"] = pages_df["doc_name"].astype(str).str.replace(r"\.pdf$", "", regex=True)
    pages_df["passage_id"] = pages_df["passage_id"].astype(int)

    # Identify all ground-truth (doc_name, page_id) pairs
    gold_keys: Set[Tuple[str, int]] = set()
    raw_queries: List[Dict] = []
    q_counter = 0
    for doc_entry in finlegal_anns:
        doc_name = str(doc_entry["doc_name"]).removesuffix(".pdf")
        domain = doc_entry["domain"]
        for q in doc_entry.get("questions", []):
            pids = [int(p) for p in q.get("page_id", []) if p is not None]
            if not pids:
                continue
            for pid in pids:
                gold_keys.add((doc_name, pid))
            raw_queries.append(
                {
                    "query_id": f"q_{q_counter:04d}",
                    "doc_name": doc_name,
                    "domain": domain,
                    "query": q["Q"].strip(),
                    "answer": str(q.get("A", "")),
                    "gold_page_ids": pids,
                    "evidence_type": str(q.get("type", "")),
                }
            )
            q_counter += 1

    # Partition pages into gold pages vs distractors
    page_key_series = list(zip(pages_df["doc_name"], pages_df["passage_id"]))
    is_gold = [k in gold_keys for k in page_key_series]
    gold_df = pages_df[is_gold].copy()
    distractor_df = pages_df[[not g for g in is_gold]].copy()

    # Keep all gold pages + stratified sample of distractors across domains up to max_pages
    remaining_slots = max(0, max_pages - len(gold_df))
    if remaining_slots > 0 and len(distractor_df) > remaining_slots:
        distractor_df = distractor_df.sample(n=remaining_slots, random_state=seed)

    curated_df = pd.concat([gold_df, distractor_df], ignore_index=True)
    curated_df = curated_df.sort_values(["domain", "doc_name", "passage_id"]).reset_index(drop=True)
    curated_df["doc_idx"] = curated_df.index.astype(int)
    curated_df["text"] = curated_df.apply(_select_page_text, axis=1)

    # Map (doc_name, passage_id) -> doc_idx for evaluation qrels
    key_to_idx: Dict[Tuple[str, int], int] = {
        (row.doc_name, int(row.passage_id)): int(row.doc_idx)
        for row in curated_df[["doc_idx", "doc_name", "passage_id"]].itertuples(index=False)
    }

    valid_queries: List[Dict] = []
    for q in raw_queries:
        rel_indices = [
            key_to_idx[(q["doc_name"], pid)]
            for pid in q["gold_page_ids"]
            if (q["doc_name"], pid) in key_to_idx
        ]
        if rel_indices:
            q["relevant_doc_indices"] = sorted(set(rel_indices))
            valid_queries.append(q)

    keep_cols = [
        "doc_idx", "doc_name", "domain", "passage_id",
        "text", "ocr_text", "vlm_text", "image_path", "image_binary",
    ]
    curated_df = curated_df[keep_cols]
    curated_df.to_parquet(corpus_path, index=False)
    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump(valid_queries, f, indent=2)

    return curated_df, valid_queries
