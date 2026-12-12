# Enterprise Knowledge Retrieval for Financial & Legal Intelligence

A hybrid multimodal information retrieval system built over real financial reports and legal/regulatory documents (`MMDocIR`), covering all five phases of Assignment 1:

1. **Phase 1 — Classical IR**: Custom text preprocessing (tokenization, normalization, stopword removal, stemming & lemmatization), from-scratch **Inverted Index** and **Positional Index**, **Boolean Retrieval** (`AND`/`OR`/`NOT`/parentheses), **Phrase Queries**, **TF-IDF** cosine ranking, and **Okapi BM25**.
2. **Phase 2 — Dense Retrieval**: Sentence-BERT / BGE bi-encoder embeddings (`BAAI/bge-small-en-v1.5`, `all-MiniLM-L6-v2`) with **Cosine Similarity** vs **Dot-Product** retrieval, plus **ColBERT-style Late Interaction (`MaxSim`)** over token-level transformer embeddings.
3. **Phase 3 — Two-Stage Re-ranking**: Stage-1 Top-50 candidate generation (BM25 / Dense) followed by Stage-2 **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-ranking, with before-vs-after rank-shift analysis.
4. **Phase 4 — Evaluation & Analysis**: Precision@k, Recall@k, MAP, MRR, and nDCG@k across Financial and Legal evaluation queries, plus concrete Vocabulary Mismatch diagnostics.
5. **Phase 5 — Multimodal Extension**: Modality-specific embeddings using **CLIP (`openai/clip-vit-base-patch32`)** over actual document page renders (tables, earnings charts, scanned legal documents) combined with dense text embeddings via both **Early Fusion** and **Late Fusion**.

## Dataset Notes

- Loads `MMDocIR/MMDocIR_Train_Dataset` (`annotations_top1_negative/TAT-DQA_train.jsonl` and `DUDE_train.jsonl`) using Hugging Face `datasets.load_dataset`.
- Uses `MMDocIR/MMDocIR_Evaluation_Dataset` (`MMDocIR_pages.parquet` + `MMDocIR_annotations.jsonl`) for `Financial report` and `Laws` documents containing aligned `ocr_text`, `vlm_text`, `image_binary` page renders, and page-level ground-truth `qrels` with modality tags (`Chart`, `Table`, `Figure`, `Pure-text`). *(The full image-only parquet files in `MMDocIR_Train_Dataset` total ~49 GB and omit pre-extracted OCR text, so the curated Financial & Legal multimodal benchmark combines both datasets cleanly.)*

## Project Structure

```text
finlegal-multimodal-ir/
├── src/
│   ├── data_loader.py       # Hugging Face dataset loader + curated Fin/Legal corpus builder
│   ├── preprocessing.py     # Tokenization, normalization, stopwords, stemming & lemmatization
│   ├── classical_ir.py      # InvertedIndex, PositionalIndex, Boolean, Phrase, TF-IDF, BM25
│   ├── dense_ir.py          # Bi-Encoder (Cosine & Dot-Product) + ColBERT MaxSim Late Interaction
│   ├── reranker.py          # Two-Stage Cross-Encoder re-ranking & rank-shift tracking
│   ├── evaluation.py        # P@k, Recall@k, MAP, MRR, nDCG@k & Vocabulary Mismatch analyzer
│   └── multimodal_ir.py     # CLIP image/text embeddings + Early Fusion & Late Fusion
├── tests/
│   └── test_ir_components.py
├── run_all.py               # End-to-end execution script producing metrics & plots
├── build_notebook.py        # Generates the structured Jupyter Notebook
├── Financial_Legal_Multimodal_IR_Assignment.ipynb
├── REPORT.md
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_all.py
```
