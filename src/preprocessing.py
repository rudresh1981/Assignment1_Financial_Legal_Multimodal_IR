"""
Phase 1: Text Preprocessing Module for Financial & Legal IR.

Implements:
- Tokenization (preserving financial years, section numbers, and alphanumeric terms)
- Normalization (lowercasing, Unicode NFKC, punctuation stripping)
- Stopword removal (NLTK English stopwords with domain-safe options)
- Stemming (PorterStemmer) and Lemmatization (WordNetLemmatizer)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

NormMode = Literal["stem", "lemma", "none"]

_FALLBACK_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "or", "not", "but", "if", "into",
    "such", "their", "they", "them", "there", "than", "then", "so", "can",
    "could", "would", "should", "may", "might", "shall", "must", "have", "had",
    "been", "being", "do", "does", "did", "which", "who", "whom", "what",
    "when", "where", "why", "how", "all", "any", "both", "each", "more",
    "most", "other", "some", "no", "nor", "only", "own", "same", "too", "very",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora quietly if not already cached."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


def get_stopwords(extra_stopwords: Optional[Set[str]] = None) -> Set[str]:
    """Return English stopwords set with optional domain additions."""
    ensure_nltk_resources()
    try:
        sw = set(stopwords.words("english"))
    except Exception:
        sw = set(_FALLBACK_STOPWORDS)
    if extra_stopwords:
        sw |= extra_stopwords
    return sw


@dataclass
class PreprocessingStats:
    """Summary of vocabulary compression across preprocessing stages."""
    num_docs: int
    raw_token_count: int
    normalized_token_count: int
    no_stop_token_count: int
    final_token_count: int
    raw_vocab_size: int
    normalized_vocab_size: int
    no_stop_vocab_size: int
    final_vocab_size: int


class TextPreprocessor:
    """Configurable financial & legal text preprocessor."""

    def __init__(
        self,
        remove_stopwords: bool = True,
        norm_mode: NormMode = "stem",
        min_token_len: int = 2,
        extra_stopwords: Optional[Set[str]] = None,
    ) -> None:
        ensure_nltk_resources()
        self.remove_stopwords = remove_stopwords
        self.norm_mode = norm_mode
        self.min_token_len = min_token_len
        self.stopwords = get_stopwords(extra_stopwords)
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()

    def normalize_text(self, text: str) -> str:
        """Unicode normalize, lowercase, and collapse whitespace."""
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", str(text))
        text = text.lower()
        return re.sub(r"\s+", " ", text).strip()

    def tokenize(self, text: str) -> List[str]:
        """Extract normalized alphanumeric tokens (keeps years like 2019, section ids)."""
        norm = self.normalize_text(text)
        raw_tokens = _TOKEN_RE.findall(norm)
        # Split compound punctuation tokens like 'revenue/margin' while keeping decimals/numbers
        tokens: List[str] = []
        for tok in raw_tokens:
            if "/" in tok or "-" in tok or "_" in tok:
                parts = [p for p in re.split(r"[/_-]+", tok) if p]
                tokens.extend(parts)
            else:
                tokens.append(tok.strip("."))
        return [t for t in tokens if len(t) >= self.min_token_len or t.isdigit()]

    def filter_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords while keeping digits/years."""
        if not self.remove_stopwords:
            return tokens
        return [t for t in tokens if t not in self.stopwords]

    def stem_or_lemmatize(self, tokens: List[str], mode: Optional[NormMode] = None) -> List[str]:
        """Apply stemming, lemmatization, or identity transform."""
        active_mode = mode or self.norm_mode
        if active_mode == "stem":
            return [self.stemmer.stem(t) for t in tokens]
        if active_mode == "lemma":
            return [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens

    def preprocess(
        self,
        text: str,
        remove_stopwords: Optional[bool] = None,
        norm_mode: Optional[NormMode] = None,
    ) -> List[str]:
        """Full preprocessing pipeline: normalize -> tokenize -> stopwords -> stem/lemma."""
        tokens = self.tokenize(text)
        use_stop = self.remove_stopwords if remove_stopwords is None else remove_stopwords
        if use_stop:
            tokens = [t for t in tokens if t not in self.stopwords]
        return self.stem_or_lemmatize(tokens, mode=norm_mode)

    def analyze_corpus(self, texts: List[str]) -> PreprocessingStats:
        """Measure token counts and vocabulary sizes at every pipeline stage."""
        raw_vocab, norm_vocab, nostop_vocab, final_vocab = set(), set(), set(), set()
        raw_count = norm_count = nostop_count = final_count = 0

        for text in texts:
            raw_ws = (text or "").split()
            raw_count += len(raw_ws)
            raw_vocab.update(raw_ws)

            norm_toks = self.tokenize(text)
            norm_count += len(norm_toks)
            norm_vocab.update(norm_toks)

            nostop_toks = [t for t in norm_toks if t not in self.stopwords]
            nostop_count += len(nostop_toks)
            nostop_vocab.update(nostop_toks)

            final_toks = self.stem_or_lemmatize(nostop_toks)
            final_count += len(final_toks)
            final_vocab.update(final_toks)

        return PreprocessingStats(
            num_docs=len(texts),
            raw_token_count=raw_count,
            normalized_token_count=norm_count,
            no_stop_token_count=nostop_count,
            final_token_count=final_count,
            raw_vocab_size=len(raw_vocab),
            normalized_vocab_size=len(norm_vocab),
            no_stop_vocab_size=len(nostop_vocab),
            final_vocab_size=len(final_vocab),
        )
