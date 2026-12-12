# Data Directory
- `finlegal_queries.json` and `finlegal_corpus.parquet` are generated local cache files and are excluded from Git.
- Running `python run_all.py` or executing the notebook builds these files from `MMDocIR/MMDocIR_Evaluation_Dataset` via `src/data_loader.py`; this requires Hugging Face access unless the source files are already cached.
