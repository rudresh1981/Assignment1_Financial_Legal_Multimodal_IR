"""Offline tests for loading an existing local benchmark cache."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data_loader import build_or_load_finlegal_benchmark


class TestOfflineDataLoader(unittest.TestCase):
    def test_existing_cache_loads_without_remote_access(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            expected_corpus = pd.DataFrame(
                [{"doc_idx": 0, "doc_name": "sample", "text": "financial evidence"}]
            )
            expected_queries = [{"query_id": "q1", "query": "revenue"}]
            expected_corpus.to_parquet(data_dir / "finlegal_corpus.parquet", index=False)
            (data_dir / "finlegal_queries.json").write_text(
                json.dumps(expected_queries), encoding="utf-8"
            )

            with (
                patch("src.data_loader.hf_hub_download", side_effect=AssertionError("network access")),
                patch("src.data_loader.load_dataset", side_effect=AssertionError("network access")),
            ):
                corpus, queries = build_or_load_finlegal_benchmark(data_dir)

        self.assertEqual(corpus["text"].tolist(), ["financial evidence"])
        self.assertEqual(queries, expected_queries)


if __name__ == "__main__":
    unittest.main()
