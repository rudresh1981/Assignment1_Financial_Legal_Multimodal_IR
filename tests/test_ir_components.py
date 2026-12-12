"""Unit tests for Classical IR indexing, retrieval, and evaluation metrics."""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from src.classical_ir import (
    BM25Retriever,
    BooleanRetriever,
    InvertedIndex,
    PhraseRetriever,
    PositionalIndex,
    TFIDFRetriever,
)
from src.evaluation import (
    average_precision,
    evaluate_run,
    find_vocabulary_mismatch_cases,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.preprocessing import TextPreprocessor


class TestClassicalIRAndMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = [
            "Consolidated statements of cash flows show strong quarterly revenue growth and operating margin.",
            "Indemnification obligations and breach of contract remedies are governed by Section 12.",
            "Annual audit summary covering internal controls and consolidated financial statements.",
            "Cash flows from operating activities increased due to revenue expansion.",
        ]
        with patch("nltk.download", return_value=False):
            self.prep = TextPreprocessor(remove_stopwords=True, norm_mode="stem")
            self.prep_phrase = TextPreprocessor(remove_stopwords=False, norm_mode="none")
        self.toks = [self.prep.preprocess(d) for d in self.docs]
        self.toks_phrase = [self.prep_phrase.preprocess(d) for d in self.docs]
        self.inv = InvertedIndex().build(self.toks)
        self.pos = PositionalIndex().build(self.toks_phrase)

    def test_boolean_and_or_not(self) -> None:
        br = BooleanRetriever(self.inv, self.prep)
        self.assertEqual(br.search("revenue AND margin"), [0])
        self.assertEqual(br.search("revenue OR indemnification"), [0, 1, 3])
        self.assertEqual(br.search("revenue AND NOT margin"), [3])
        self.assertEqual(br.search("revenue and margin"), [0])
        self.assertEqual(br.search("revenue AND (margin OR indemnification)"), [0])
        self.assertEqual(br.search("(revenue OR indemnification) AND NOT margin"), [1, 3])
        self.assertEqual(br.search("NOT NOT revenue"), [0, 3])
        self.assertEqual(br.search("the"), [])
        self.assertEqual(br.search("the AND revenue"), [])

    def test_boolean_rejects_malformed_expressions(self) -> None:
        br = BooleanRetriever(self.inv, self.prep)
        for query in ("revenue AND", "(revenue OR margin", "revenue OR )"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                br.search(query)

    def test_phrase_query(self) -> None:
        pr = PhraseRetriever(self.pos, self.prep_phrase)
        hits = pr.search("consolidated statements of cash flows", max_slop=0)
        self.assertEqual([d for d, _ in hits], [0])
        hits_cf = pr.search("cash flows", max_slop=0)
        self.assertEqual(set(d for d, _ in hits_cf), {0, 3})

    def test_bm25_and_tfidf_ranking(self) -> None:
        bm25 = BM25Retriever(self.inv, self.prep)
        tfidf = TFIDFRetriever(self.inv, self.prep)
        b_top = bm25.search("indemnification breach contract", top_k=2)
        t_top = tfidf.search("indemnification breach contract", top_k=2)
        self.assertEqual(b_top[0][0], 1)
        self.assertEqual(t_top[0][0], 1)

    def test_ir_metrics(self) -> None:
        ranked = [3, 1, 0, 2]
        rel = {1, 2}
        self.assertAlmostEqual(precision_at_k(ranked, rel, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, rel, 2), 0.5)
        self.assertAlmostEqual(reciprocal_rank(ranked, rel), 0.5)
        # hits at ranks 2 and 4 -> (1/2 + 2/4)/2 = 0.5
        self.assertAlmostEqual(average_precision(ranked, rel, k=4), 0.5)
        dcg = 1 / math.log2(3) + 1 / math.log2(5)
        idcg = 1 / math.log2(2) + 1 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(ranked, rel, 4), dcg / idcg, places=5)

    def test_evaluation_counts_queries_without_rankings_as_zero(self) -> None:
        result = evaluate_run({"q1": [1]}, {"q1": {1}, "q2": {2}})
        self.assertEqual(result["num_queries"], 2)
        self.assertEqual(result["MAP@50"], 0.5)
        self.assertEqual(result["MRR"], 0.5)

    def test_mismatch_snippet_matches_dense_first_hit(self) -> None:
        cases = find_vocabulary_mismatch_cases(
            queries_meta=[{"query_id": "q1", "query": "revenue", "domain": "finance"}],
            bm25_rankings={"q1": [3, 4]},
            dense_rankings={"q1": [2, 1]},
            qrels={"q1": {1, 2}},
            corpus_texts=["other", "unrelated legal text", "revenue growth evidence", "other"],
            preprocessor=self.prep,
            top_n=1,
        )
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].relevant_doc_snippet, "revenue growth evidence")


if __name__ == "__main__":
    unittest.main()
