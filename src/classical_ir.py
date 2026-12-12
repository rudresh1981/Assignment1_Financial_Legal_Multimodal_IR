"""
Phase 1: Classical Information Retrieval Engine.

Implements from scratch:
- InvertedIndex (term -> {doc_idx: tf}, document frequencies, lengths)
- PositionalIndex (term -> {doc_idx: [positions]})
- BooleanRetriever (AND / OR / NOT / parentheses over posting lists)
- PhraseRetriever (exact sequential phrase matching via positional index)
- TFIDFRetriever (log-TF * IDF vector space retrieval with cosine similarity)
- BM25Retriever (Okapi BM25 ranking)
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .preprocessing import TextPreprocessor


class InvertedIndex:
    """In-memory inverted index storing term frequencies and document statistics."""

    def __init__(self) -> None:
        self.postings: Dict[str, Dict[int, int]] = defaultdict(dict)
        self.df: Dict[str, int] = defaultdict(int)
        self.doc_lengths: List[int] = []
        self.num_docs: int = 0
        self.avg_doc_len: float = 0.0

    def build(self, tokenized_docs: Sequence[Sequence[str]]) -> "InvertedIndex":
        """Build inverted index from preprocessed token lists."""
        self.postings.clear()
        self.df.clear()
        self.doc_lengths = []
        self.num_docs = len(tokenized_docs)

        total_len = 0
        for doc_idx, tokens in enumerate(tokenized_docs):
            self.doc_lengths.append(len(tokens))
            total_len += len(tokens)
            counts = Counter(tokens)
            for term, tf in counts.items():
                self.postings[term][doc_idx] = tf
                self.df[term] += 1

        self.avg_doc_len = (total_len / self.num_docs) if self.num_docs > 0 else 0.0
        return self

    def get_doc_ids(self, term: str) -> Set[int]:
        """Return set of document indices containing `term`."""
        return set(self.postings.get(term, {}).keys())

    def stats(self) -> Dict[str, float]:
        """Return index statistics."""
        total_postings = sum(len(p) for p in self.postings.values())
        return {
            "num_docs": self.num_docs,
            "vocab_size": len(self.postings),
            "total_postings": total_postings,
            "avg_doc_len": round(self.avg_doc_len, 2),
        }


class PositionalIndex:
    """Positional index mapping term -> {doc_idx: sorted list of token positions}."""

    def __init__(self) -> None:
        self.postings: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.num_docs: int = 0

    def build(self, tokenized_docs: Sequence[Sequence[str]]) -> "PositionalIndex":
        """Build positional index preserving exact token offsets."""
        self.postings.clear()
        self.num_docs = len(tokenized_docs)
        for doc_idx, tokens in enumerate(tokenized_docs):
            for pos, term in enumerate(tokens):
                self.postings[term][doc_idx].append(pos)
        return self

    def phrase_search(self, phrase_tokens: Sequence[str], max_slop: int = 0) -> List[Tuple[int, int]]:
        """
        Find documents containing `phrase_tokens` in sequential order.

        Args:
            phrase_tokens: Preprocessed tokens forming the phrase.
            max_slop: 0 requires exact adjacent positions (pos[i+1] == pos[i] + 1).
                      >0 allows up to `max_slop` intervening tokens.

        Returns:
            List of (doc_idx, match_count) sorted by descending match_count.
        """
        if not phrase_tokens:
            return []
        if len(phrase_tokens) == 1:
            p = self.postings.get(phrase_tokens[0], {})
            return sorted(((d, len(pos)) for d, pos in p.items()), key=lambda x: (-x[1], x[0]))

        # Intersect candidate documents containing all phrase terms
        doc_sets = [set(self.postings.get(t, {}).keys()) for t in phrase_tokens]
        if any(not s for s in doc_sets):
            return []
        candidates = set.intersection(*doc_sets)

        results: List[Tuple[int, int]] = []
        for doc_idx in candidates:
            pos_lists = [self.postings[t][doc_idx] for t in phrase_tokens]
            # Walk anchors from the first term and verify sequential offsets
            matches = 0
            for start_pos in pos_lists[0]:
                prev = start_pos
                matched = True
                for k in range(1, len(pos_lists)):
                    # Find smallest position in pos_lists[k] > prev within 1 + max_slop
                    found = None
                    for cand_pos in pos_lists[k]:
                        gap = cand_pos - prev
                        if 1 <= gap <= 1 + max_slop:
                            found = cand_pos
                            break
                        if cand_pos > prev + 1 + max_slop:
                            break
                    if found is None:
                        matched = False
                        break
                    prev = found
                if matched:
                    matches += 1
            if matches > 0:
                results.append((doc_idx, matches))

        results.sort(key=lambda x: (-x[1], x[0]))
        return results


class BooleanRetriever:
    """Boolean query evaluator supporting AND, OR, NOT, and parentheses."""

    _QUERY_TOKEN_RE = re.compile(r"\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+")

    def __init__(self, index: InvertedIndex, preprocessor: TextPreprocessor) -> None:
        self.index = index
        self.preprocessor = preprocessor
        self.all_docs: Set[int] = set(range(index.num_docs))

    def _to_postfix(self, tokens: List[str]) -> List[str]:
        precedence = {"NOT": 3, "AND": 2, "OR": 1}
        output: List[str] = []
        ops: List[str] = []
        expect_operand = True
        depth = 0

        for tok in tokens:
            if tok == "(":
                if not expect_operand:
                    raise ValueError("Missing operator before '('.")
                depth += 1
                ops.append(tok)
                expect_operand = True
            elif tok == ")":
                if expect_operand or depth == 0:
                    raise ValueError("Unexpected ')'.")
                while ops and ops[-1] != "(":
                    output.append(ops.pop())
                ops.pop()
                depth -= 1
                if ops and ops[-1] == "NOT":
                    output.append(ops.pop())
                expect_operand = False
            elif tok == "NOT":
                if not expect_operand:
                    raise ValueError("Missing operator before NOT.")
                ops.append(tok)
            elif tok in ("AND", "OR"):
                if expect_operand:
                    raise ValueError(f"Unexpected operator {tok}.")
                while (
                    ops
                    and ops[-1] != "("
                    and precedence[ops[-1]] >= precedence[tok]
                ):
                    output.append(ops.pop())
                ops.append(tok)
                expect_operand = True
            else:
                if not expect_operand:
                    raise ValueError("Missing operator between terms.")
                output.append(tok)
                expect_operand = False

        if expect_operand:
            raise ValueError("Boolean query ends with an operator or empty group.")
        if depth:
            raise ValueError("Unmatched '(' in Boolean query.")
        while ops:
            op = ops.pop()
            output.append(op)
        return output

    def _insert_implicit_ands(self, raw_tokens: List[str]) -> List[str]:
        """Insert AND between adjacent terms if the user omits explicit operators."""
        out: List[str] = []
        binary_ops = {"AND", "OR"}
        for tok in raw_tokens:
            if out:
                prev = out[-1]
                prev_is_operand = prev not in binary_ops and prev not in {"NOT", "("}
                curr_is_operand_or_not_or_lparen = tok not in binary_ops and tok != ")"
                if prev_is_operand and curr_is_operand_or_not_or_lparen:
                    out.append("AND")
            out.append(tok)
        return out

    def search(self, query: str) -> List[int]:
        """Evaluate Boolean expression and return sorted matching doc indices."""
        raw_tokens = self._QUERY_TOKEN_RE.findall(query.strip())
        if not raw_tokens:
            return []
        raw_tokens = [
            tok.upper() if tok.upper() in {"AND", "OR", "NOT"} else tok
            for tok in raw_tokens
        ]
        tokens = self._insert_implicit_ands(raw_tokens)
        postfix = self._to_postfix(tokens)

        stack: List[Set[int]] = []
        for tok in postfix:
            if tok == "NOT":
                stack.append(self.all_docs - stack.pop())
            elif tok == "AND":
                b = stack.pop()
                a = stack.pop()
                stack.append(a & b)
            elif tok == "OR":
                b = stack.pop()
                a = stack.pop()
                stack.append(a | b)
            else:
                terms = self.preprocessor.preprocess(tok)
                if not terms:
                    stack.append(set())
                else:
                    posting = set.intersection(*(self.index.get_doc_ids(t) for t in terms))
                    stack.append(posting)

        if len(stack) != 1:
            raise ValueError("Malformed Boolean query.")
        return sorted(stack[0])


class PhraseRetriever:
    """Exact and proximity phrase search backed by a PositionalIndex."""

    def __init__(
        self,
        positional_index: PositionalIndex,
        preprocessor: TextPreprocessor,
    ) -> None:
        self.positional_index = positional_index
        self.preprocessor = preprocessor

    def search(self, phrase: str, max_slop: int = 0, top_k: int = 10) -> List[Tuple[int, int]]:
        """Return top-k (doc_idx, phrase_occurrence_count) pairs."""
        # Note: for phrase queries, keep exact token adjacency unless caller sets max_slop > 0.
        tokens = self.preprocessor.preprocess(phrase)
        hits = self.positional_index.phrase_search(tokens, max_slop=max_slop)
        return hits[:top_k]


class TFIDFRetriever:
    """Vector Space Model using sublinear TF * IDF weights and cosine similarity."""

    def __init__(self, index: InvertedIndex, preprocessor: TextPreprocessor) -> None:
        self.index = index
        self.preprocessor = preprocessor
        self.idf: Dict[str, float] = {}
        self.doc_norms: List[float] = [0.0] * index.num_docs
        self._build_weights()

    def _build_weights(self) -> None:
        n = self.index.num_docs
        for term, df in self.index.df.items():
            # Smooth IDF to avoid zeroing out very frequent domain terms
            self.idf[term] = math.log10((n + 1) / (df + 1)) + 1.0

        sq_norms = [0.0] * n
        for term, posting in self.index.postings.items():
            idf = self.idf[term]
            for doc_idx, tf in posting.items():
                w = (1.0 + math.log10(tf)) * idf
                sq_norms[doc_idx] += w * w
        self.doc_norms = [math.sqrt(s) if s > 0 else 1.0 for s in sq_norms]

    def score_all(self, query: str) -> List[float]:
        """Compute TF-IDF cosine similarity scores across all documents."""
        q_tokens = self.preprocessor.preprocess(query)
        scores = [0.0] * self.index.num_docs
        if not q_tokens:
            return scores

        q_counts = Counter(q_tokens)
        q_weights: Dict[str, float] = {}
        q_sq = 0.0
        for term, tf in q_counts.items():
            if term in self.idf:
                w = (1.0 + math.log10(tf)) * self.idf[term]
                q_weights[term] = w
                q_sq += w * w

        q_norm = math.sqrt(q_sq) if q_sq > 0 else 1.0
        for term, qw in q_weights.items():
            idf = self.idf[term]
            for doc_idx, tf in self.index.postings[term].items():
                dw = (1.0 + math.log10(tf)) * idf
                scores[doc_idx] += qw * dw

        for doc_idx in range(self.index.num_docs):
            if scores[doc_idx] > 0:
                scores[doc_idx] /= (self.doc_norms[doc_idx] * q_norm)
        return scores

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return top-k (doc_idx, cosine_score) pairs."""
        scores = self.score_all(query)
        ranked = sorted(
            ((i, s) for i, s in enumerate(scores) if s > 0),
            key=lambda x: -x[1],
        )
        return ranked[:top_k]


class BM25Retriever:
    """Okapi BM25 retriever implemented directly over InvertedIndex."""

    def __init__(
        self,
        index: InvertedIndex,
        preprocessor: TextPreprocessor,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.index = index
        self.preprocessor = preprocessor
        self.k1 = k1
        self.b = b
        self.idf: Dict[str, float] = {}
        self._compute_idf()

    def _compute_idf(self) -> None:
        n = self.index.num_docs
        for term, df in self.index.df.items():
            # Robertson-Sparck Jones BM25+ style non-negative IDF
            self.idf[term] = math.log(((n - df + 0.5) / (df + 0.5)) + 1.0)

    def score_all(self, query: str) -> List[float]:
        """Compute BM25 scores for all documents."""
        q_tokens = self.preprocessor.preprocess(query)
        scores = [0.0] * self.index.num_docs
        if not q_tokens or self.index.avg_doc_len == 0:
            return scores

        avgdl = self.index.avg_doc_len
        for term in q_tokens:
            if term not in self.index.postings:
                continue
            idf = self.idf[term]
            for doc_idx, tf in self.index.postings[term].items():
                dl = self.index.doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[doc_idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return top-k (doc_idx, bm25_score) pairs."""
        scores = self.score_all(query)
        ranked = sorted(
            ((i, s) for i, s in enumerate(scores) if s > 0),
            key=lambda x: -x[1],
        )
        return ranked[:top_k]
