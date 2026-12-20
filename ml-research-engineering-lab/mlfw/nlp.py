"""Natural-language-processing components for the mlfw framework.

Part 5/8 of mega-project 3/5 (ML framework).  Everything here is implemented
from scratch on top of NumPy only -- no scikit-learn, no NLTK, no torch:

* text normalisation, including dedicated Arabic normalisation
  (tashkeel/tatweel removal, alef/hamza unification, teh-marbuta and
  alef-maksura folding, Arabic-Indic digit conversion);
* tokenizers: word level, character level, and a byte-pair-encoding (BPE)
  trainer/encoder learned from a corpus;
* a :class:`Vocabulary` with special tokens and frequency cut-offs;
* :class:`CountVectorizer` and :class:`TfidfVectorizer` (n-gram ranges,
  document-frequency filtering, sublinear tf, l1/l2 normalisation);
* word embeddings: random initialisation plus co-occurrence -> PPMI -> SVD
  embeddings, cosine similarity, nearest neighbours and analogies;
* an n-gram language model with add-k smoothing, sentence probability,
  perplexity and sampling/greedy generation;
* seq2seq basics: an RNN encoder, Bahdanau (additive) or scaled dot-product
  attention, an RNN decoder, teacher-forced forward pass and greedy decode;
* a small built-in Arabic demo corpus and a deterministic synthetic English
  corpus generator used by :func:`run_benchmark`.

Running the module directly trains/evaluates all of the above on the
generated + Arabic sample text and writes measured results to
``results/nlp_benchmark.json`` next to the package root::

    python -m mlfw.nlp
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "PAD", "UNK", "BOS", "EOS",
    "normalize_arabic", "normalize_text", "tokenize_words", "ngrams",
    "pad_sequences", "Vocabulary", "WordTokenizer", "CharTokenizer",
    "BPETokenizer", "CountVectorizer", "TfidfVectorizer",
    "cosine_similarity", "pairwise_cosine",
    "EmbeddingMatrix", "cooccurrence_matrix", "ppmi_matrix",
    "train_cooccurrence_embeddings",
    "NGramLanguageModel",
    "softmax", "scaled_dot_product_attention", "EncoderDecoderAttention",
    "ARABIC_DEMO_CORPUS", "generate_corpus", "run_benchmark",
]

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<s>", "</s>"
SPECIALS = [PAD, UNK, BOS, EOS]

# ---------------------------------------------------------------------------
# Normalisation (generic + Arabic)
# ---------------------------------------------------------------------------

# Arabic diacritics (tashkeel): fathatan..sukun, superscript alef, etc.
_ARABIC_DIACRITICS = re.compile(
    "[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4"
    "\u06E7\u06E8\u06EA-\u06ED]"
)
_TATWEEL = "\u0640"  # kashida elongation character

_ALEF_FORMS = {
    "\u0622": "\u0627",  # آ -> ا
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
}
_HAMZA_FORMS = {
    "\u0624": "\u0648",  # ؤ -> و
    "\u0626": "\u064A",  # ئ -> ي
}
_ARABIC_INDIC = {chr(0x0660 + i): str(i) for i in range(10)}
_EASTERN_ARABIC_INDIC = {chr(0x06F0 + i): str(i) for i in range(10)}


def normalize_arabic(
    text: str,
    *,
    strip_diacritics: bool = True,
    strip_tatweel: bool = True,
    unify_alef: bool = True,
    unify_hamza: bool = True,
    teh_marbuta_to_heh: bool = True,
    alef_maksura_to_yeh: bool = True,
    digits_to_western: bool = True,
) -> str:
    """Normalise Arabic text for downstream tokenisation.

    Defaults implement the usual recipe: remove vowel marks (tashkeel) and
    tatweel, fold every alef variant to bare alef, fold hamza carriers to
    their base letters, fold teh marbuta (ة) to heh (ه) and alef maksura
    (ى) to yeh (ي), and convert Arabic-Indic digits (٠١٢٣…) to 0-9.
    Each step can be switched off independently.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    text = unicodedata.normalize("NFC", text)
    if strip_diacritics:
        text = _ARABIC_DIACRITICS.sub("", text)
    if strip_tatweel:
        text = text.replace(_TATWEEL, "")
    table: Dict[str, str] = {}
    if unify_alef:
        table.update(_ALEF_FORMS)
    if unify_hamza:
        table.update(_HAMZA_FORMS)
    if teh_marbuta_to_heh:
        table["\u0629"] = "\u0647"  # ة -> ه
    if alef_maksura_to_yeh:
        table["\u0649"] = "\u064A"  # ى -> ي
    if digits_to_western:
        table.update(_ARABIC_INDIC)
        table.update(_EASTERN_ARABIC_INDIC)
    if table:
        text = text.translate(str.maketrans(table))
    return text


def normalize_text(
    text: str,
    *,
    lowercase: bool = True,
    arabic: bool = True,
    strip_accents: bool = False,
    collapse_whitespace: bool = True,
) -> str:
    """Generic normalisation: optional Arabic folding + case/space handling."""
    if arabic:
        text = normalize_arabic(text)
    if strip_accents:
        decomposed = unicodedata.normalize("NFKD", text)
        text = "".join(c for c in decomposed if not unicodedata.combining(c))
    if lowercase:
        text = text.lower()
    if collapse_whitespace:
        text = re.sub(r"\s+", " ", text).strip()
    return text


_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)?", re.UNICODE)


def tokenize_words(text: str, *, lowercase: bool = True,
                   arabic_normalize: bool = True) -> List[str]:
    """Split text into word tokens (letters/digits, internal apostrophes).

    Works for Latin and Arabic script alike because the pattern is
    Unicode-aware.  Punctuation is dropped.
    """
    if arabic_normalize:
        text = normalize_arabic(text)
    if lowercase:
        text = text.lower()
    return _WORD_RE.findall(text)


def ngrams(tokens: Sequence[str], n: int) -> List[Tuple[str, ...]]:
    """All contiguous n-grams of ``tokens`` (empty if len(tokens) < n)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def pad_sequences(sequences: Sequence[Sequence[int]], pad_id: int = 0,
                  max_len: Optional[int] = None,
                  padding: str = "post") -> np.ndarray:
    """Pad integer sequences to a rectangular ``(batch, max_len)`` array."""
    if padding not in ("post", "pre"):
        raise ValueError("padding must be 'post' or 'pre'")
    seqs = [list(s) for s in sequences]
    if max_len is None:
        max_len = max((len(s) for s in seqs), default=0)
    out = np.full((len(seqs), max_len), pad_id, dtype=np.int64)
    for i, seq in enumerate(seqs):
        seq = seq[:max_len]
        if not seq:
            continue
        if padding == "post":
            out[i, :len(seq)] = seq
        else:
            out[i, max_len - len(seq):] = seq
    return out


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class Vocabulary:
    """Token <-> id mapping with special tokens and frequency cut-offs.

    Special tokens always occupy the first ids (``<pad>`` = 0 by default).
    Remaining tokens are ordered by descending frequency, ties broken
    alphabetically so builds are fully deterministic.
    """

    def __init__(self, specials: Sequence[str] = (PAD, UNK, BOS, EOS)):
        self.itos: List[str] = []
        self.stoi: Dict[str, int] = {}
        self.frequencies: Counter = Counter()
        for tok in specials:
            self._add(tok)
        self.specials = list(specials)

    def _add(self, token: str) -> int:
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)
        return self.stoi[token]

    @classmethod
    def build(cls, tokenized: Iterable[Sequence[str]], min_freq: int = 1,
              max_size: Optional[int] = None,
              specials: Sequence[str] = (PAD, UNK, BOS, EOS)) -> "Vocabulary":
        vocab = cls(specials=specials)
        counter: Counter = Counter()
        for tokens in tokenized:
            counter.update(tokens)
        vocab.frequencies = counter
        ranked = sorted(
            ((tok, c) for tok, c in counter.items()
             if c >= min_freq and tok not in vocab.stoi),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for tok, _ in ranked:
            if max_size is not None and len(vocab) >= max_size:
                break
            vocab._add(tok)
        return vocab

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    @property
    def pad_id(self) -> int:
        return self.stoi.get(PAD, 0)

    @property
    def unk_id(self) -> int:
        return self.stoi.get(UNK, 0)

    @property
    def bos_id(self) -> int:
        return self.stoi.get(BOS, 0)

    @property
    def eos_id(self) -> int:
        return self.stoi.get(EOS, 0)

    def encode(self, tokens: Sequence[str], add_bos: bool = False,
               add_eos: bool = False) -> List[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in tokens]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Sequence[int], skip_specials: bool = True) -> List[str]:
        out = []
        for i in ids:
            tok = self.itos[int(i)] if 0 <= int(i) < len(self.itos) else UNK
            if skip_specials and tok in self.specials:
                continue
            out.append(tok)
        return out

    def to_dict(self) -> dict:
        return {"itos": list(self.itos), "specials": list(self.specials),
                "frequencies": dict(self.frequencies)}

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        vocab = cls(specials=data.get("specials", (PAD, UNK, BOS, EOS)))
        for tok in data["itos"]:
            vocab._add(tok)
        vocab.frequencies = Counter(data.get("frequencies", {}))
        return vocab


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------

class WordTokenizer:
    """Word-level tokenizer backed by a :class:`Vocabulary`."""

    def __init__(self, lowercase: bool = True, arabic_normalize: bool = True):
        self.lowercase = lowercase
        self.arabic_normalize = arabic_normalize
        self.vocab: Optional[Vocabulary] = None

    def tokenize(self, text: str) -> List[str]:
        return tokenize_words(text, lowercase=self.lowercase,
                              arabic_normalize=self.arabic_normalize)

    def fit(self, texts: Iterable[str], min_freq: int = 1,
            max_size: Optional[int] = None) -> "WordTokenizer":
        self.vocab = Vocabulary.build(
            (self.tokenize(t) for t in texts),
            min_freq=min_freq, max_size=max_size)
        return self

    def _require_vocab(self) -> Vocabulary:
        if self.vocab is None:
            raise RuntimeError("tokenizer is not fitted yet")
        return self.vocab

    def encode(self, text: str, add_bos: bool = False,
               add_eos: bool = False) -> List[int]:
        return self._require_vocab().encode(
            self.tokenize(text), add_bos=add_bos, add_eos=add_eos)

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self._require_vocab().decode(ids))

    @property
    def vocab_size(self) -> int:
        return len(self._require_vocab())


class CharTokenizer:
    """Character-level tokenizer; every distinct character is a token."""

    def __init__(self, lowercase: bool = True, arabic_normalize: bool = True):
        self.lowercase = lowercase
        self.arabic_normalize = arabic_normalize
        self.vocab: Optional[Vocabulary] = None

    def _prepare(self, text: str) -> str:
        if self.arabic_normalize:
            text = normalize_arabic(text)
        return text.lower() if self.lowercase else text

    def tokenize(self, text: str) -> List[str]:
        return list(self._prepare(text))

    def fit(self, texts: Iterable[str], min_freq: int = 1,
            max_size: Optional[int] = None) -> "CharTokenizer":
        self.vocab = Vocabulary.build(
            (self.tokenize(t) for t in texts),
            min_freq=min_freq, max_size=max_size)
        return self

    def _require_vocab(self) -> Vocabulary:
        if self.vocab is None:
            raise RuntimeError("tokenizer is not fitted yet")
        return self.vocab

    def encode(self, text: str, add_bos: bool = False,
               add_eos: bool = False) -> List[int]:
        return self._require_vocab().encode(
            self.tokenize(text), add_bos=add_bos, add_eos=add_eos)

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self._require_vocab().decode(ids))

    @property
    def vocab_size(self) -> int:
        return len(self._require_vocab())


class BPETokenizer:
    """Byte-pair-encoding tokenizer trained from scratch on a corpus.

    Training repeatedly merges the most frequent adjacent symbol pair
    (words are pre-split on whitespace, each word ends with ``</w>``).
    Encoding applies the learned merges in rank order, so unseen words
    decompose into known subwords instead of ``<unk>``.
    """

    END = "</w>"

    def __init__(self, lowercase: bool = True, arabic_normalize: bool = True):
        self.lowercase = lowercase
        self.arabic_normalize = arabic_normalize
        self.merges: List[Tuple[str, str]] = []
        self.vocab: Dict[str, int] = {}
        self._ranks: Dict[Tuple[str, str], int] = {}

    # -- training ---------------------------------------------------------
    def _words(self, texts: Iterable[str]) -> Counter:
        counter: Counter = Counter()
        for text in texts:
            counter.update(tokenize_words(
                text, lowercase=self.lowercase,
                arabic_normalize=self.arabic_normalize))
        return counter

    def train(self, texts: Iterable[str], num_merges: int = 100,
              vocab_size: Optional[int] = None) -> "BPETokenizer":
        if num_merges < 0:
            raise ValueError("num_merges must be >= 0")
        word_freqs = self._words(texts)
        if not word_freqs:
            raise ValueError("cannot train BPE on an empty corpus")
        splits: Dict[str, List[str]] = {
            w: list(w) + [self.END] for w in word_freqs
        }
        base_symbols = sorted({s for split in splits.values() for s in split})
        merges: List[Tuple[str, str]] = []
        target = num_merges
        if vocab_size is not None:
            target = min(target, max(0, vocab_size - len(base_symbols)
                                     - len(SPECIALS)))
        for _ in range(target):
            pair_counts: Counter = Counter()
            for word, split in splits.items():
                freq = word_freqs[word]
                for pair in zip(split, split[1:]):
                    pair_counts[pair] += freq
            if not pair_counts:
                break
            best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if pair_counts[best] < 2 and merges:
                # Still allow merging singletons only if nothing learned yet;
                # otherwise stop: further merges memorise single words.
                if pair_counts[best] < 2:
                    break
            merges.append(best)
            merged = best[0] + best[1]
            for word, split in splits.items():
                new_split, i = [], 0
                while i < len(split):
                    if i < len(split) - 1 and (split[i], split[i + 1]) == best:
                        new_split.append(merged)
                        i += 2
                    else:
                        new_split.append(split[i])
                        i += 1
                splits[word] = new_split
        self.merges = merges
        self._ranks = {pair: i for i, pair in enumerate(merges)}
        symbols = list(SPECIALS) + base_symbols + [a + b for a, b in merges]
        self.vocab = {tok: i for i, tok in enumerate(dict.fromkeys(symbols))}
        return self

    # -- encoding ---------------------------------------------------------
    def _encode_word(self, word: str) -> List[str]:
        symbols = list(word) + [self.END]
        while len(symbols) > 1:
            pairs = [(self._ranks.get((a, b), math.inf), i)
                     for i, (a, b) in enumerate(zip(symbols, symbols[1:]))]
            rank, idx = min(pairs)
            if rank == math.inf:
                break
            symbols = (symbols[:idx] + [symbols[idx] + symbols[idx + 1]]
                       + symbols[idx + 2:])
        return symbols

    def tokenize(self, text: str) -> List[str]:
        if not self.vocab:
            raise RuntimeError("BPE tokenizer is not trained yet")
        words = tokenize_words(text, lowercase=self.lowercase,
                               arabic_normalize=self.arabic_normalize)
        tokens: List[str] = []
        for word in words:
            tokens.extend(self._encode_word(word))
        return tokens

    def encode(self, text: str) -> List[int]:
        unk = self.vocab.get(UNK, 1)
        return [self.vocab.get(t, unk) for t in self.tokenize(text)]

    def decode(self, ids: Sequence[int]) -> str:
        inv = {i: t for t, i in self.vocab.items()}
        pieces = [inv.get(int(i), UNK) for i in ids]
        text = "".join(pieces).replace(self.END, " ")
        return re.sub(r"\s+", " ", text).strip()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def to_dict(self) -> dict:
        return {"merges": [list(m) for m in self.merges],
                "vocab": dict(self.vocab),
                "lowercase": self.lowercase,
                "arabic_normalize": self.arabic_normalize}

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        tok = cls(lowercase=data.get("lowercase", True),
                  arabic_normalize=data.get("arabic_normalize", True))
        tok.merges = [tuple(m) for m in data["merges"]]
        tok._ranks = {pair: i for i, pair in enumerate(tok.merges)}
        tok.vocab = dict(data["vocab"])
        return tok


# ---------------------------------------------------------------------------
# Vectorizers
# ---------------------------------------------------------------------------

class CountVectorizer:
    """Bag-of-words / bag-of-n-grams count matrix (dense NumPy output).

    Parameters mirror the familiar scikit-learn semantics: ``ngram_range``,
    ``min_df``/``max_df`` (int = absolute count, float = proportion),
    ``max_features`` (keep most frequent), ``binary`` counts and
    ``stop_words``.  Feature order is alphabetical for determinism.
    """

    def __init__(self, ngram_range: Tuple[int, int] = (1, 1),
                 min_df=1, max_df=1.0, max_features: Optional[int] = None,
                 binary: bool = False,
                 stop_words: Optional[Iterable[str]] = None,
                 lowercase: bool = True, arabic_normalize: bool = True):
        lo, hi = ngram_range
        if lo < 1 or hi < lo:
            raise ValueError("ngram_range must satisfy 1 <= lo <= hi")
        self.ngram_range = (lo, hi)
        self.min_df, self.max_df = min_df, max_df
        self.max_features = max_features
        self.binary = binary
        self.stop_words = set(stop_words) if stop_words else set()
        self.lowercase = lowercase
        self.arabic_normalize = arabic_normalize
        self.vocabulary_: Dict[str, int] = {}
        self.document_frequency_: Optional[np.ndarray] = None

    def _analyze(self, text: str) -> List[str]:
        tokens = [t for t in tokenize_words(
            text, lowercase=self.lowercase,
            arabic_normalize=self.arabic_normalize)
            if t not in self.stop_words]
        lo, hi = self.ngram_range
        features: List[str] = []
        for n in range(lo, hi + 1):
            features.extend(" ".join(g) for g in ngrams(tokens, n))
        return features

    def fit(self, texts: Sequence[str]) -> "CountVectorizer":
        texts = list(texts)
        if not texts:
            raise ValueError("cannot fit on an empty corpus")
        df: Counter = Counter()
        total: Counter = Counter()
        for text in texts:
            feats = self._analyze(text)
            total.update(feats)
            df.update(set(feats))
        n_docs = len(texts)
        min_df = self.min_df * n_docs if isinstance(self.min_df, float) \
            else self.min_df
        max_df = self.max_df * n_docs if isinstance(self.max_df, float) \
            else self.max_df
        kept = [f for f, d in df.items() if min_df <= d <= max_df]
        if self.max_features is not None and len(kept) > self.max_features:
            kept = sorted(kept, key=lambda f: (-total[f], f))[:self.max_features]
        kept.sort()
        self.vocabulary_ = {f: i for i, f in enumerate(kept)}
        self.document_frequency_ = np.array(
            [df[f] for f in kept], dtype=np.float64)
        self._n_docs_fit = n_docs
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not self.vocabulary_ and self.document_frequency_ is None:
            raise RuntimeError("vectorizer is not fitted yet")
        texts = list(texts)
        out = np.zeros((len(texts), len(self.vocabulary_)), dtype=np.float64)
        for row, text in enumerate(texts):
            for feat in self._analyze(text):
                idx = self.vocabulary_.get(feat)
                if idx is not None:
                    out[row, idx] += 1.0
        if self.binary:
            np.clip(out, 0, 1, out=out)
        return out

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)

    def get_feature_names(self) -> List[str]:
        return [f for f, _ in sorted(self.vocabulary_.items(),
                                      key=lambda kv: kv[1])]


class TfidfVectorizer(CountVectorizer):
    """TF-IDF weighting on top of :class:`CountVectorizer`.

    ``idf = ln((1 + n_docs) / (1 + df)) + 1`` with ``smooth_idf=True``
    (the scikit-learn default), optional ``sublinear_tf`` (``1 + ln tf``)
    and row ``norm`` in {``"l2"``, ``"l1"``, ``None``}.
    """

    def __init__(self, *args, norm: Optional[str] = "l2",
                 use_idf: bool = True, smooth_idf: bool = True,
                 sublinear_tf: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        if norm not in ("l1", "l2", None):
            raise ValueError("norm must be 'l1', 'l2' or None")
        self.norm, self.use_idf = norm, use_idf
        self.smooth_idf, self.sublinear_tf = smooth_idf, sublinear_tf
        self.idf_: Optional[np.ndarray] = None

    def fit(self, texts: Sequence[str]) -> "TfidfVectorizer":
        super().fit(texts)
        n = float(self._n_docs_fit)
        df = self.document_frequency_
        if self.smooth_idf:
            self.idf_ = np.log((1.0 + n) / (1.0 + df)) + 1.0
        else:
            self.idf_ = np.log(n / np.maximum(df, 1.0)) + 1.0
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        counts = super().transform(texts)
        tf = counts.copy()
        if self.sublinear_tf:
            mask = tf > 0
            tf[mask] = 1.0 + np.log(tf[mask])
        if self.use_idf:
            if self.idf_ is None:
                raise RuntimeError("vectorizer is not fitted yet")
            tf = tf * self.idf_
        if self.norm == "l2":
            denom = np.linalg.norm(tf, axis=1, keepdims=True)
        elif self.norm == "l1":
            denom = np.abs(tf).sum(axis=1, keepdims=True)
        else:
            denom = None
        if denom is not None:
            tf = tf / np.where(denom == 0, 1.0, denom)
        return tf


# ---------------------------------------------------------------------------
# Similarity + embeddings
# ---------------------------------------------------------------------------

def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors (0.0 if either is the zero vector)."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def pairwise_cosine(matrix: np.ndarray) -> np.ndarray:
    """Row-by-row cosine similarity matrix, clipped to [-1, 1]."""
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit = matrix / np.where(norms == 0, 1.0, norms)
    return np.clip(unit @ unit.T, -1.0, 1.0)


class EmbeddingMatrix:
    """A word-embedding table with similarity / analogy queries."""

    def __init__(self, words: Sequence[str], vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != len(words):
            raise ValueError("vectors must have shape (len(words), dim)")
        self.words = list(words)
        self.vectors = vectors
        self.index = {w: i for i, w in enumerate(self.words)}

    @classmethod
    def random(cls, words: Sequence[str], dim: int = 50, seed: int = 0,
               scale: Optional[float] = None) -> "EmbeddingMatrix":
        """Xavier-style random initialisation (deterministic given ``seed``)."""
        rng = np.random.default_rng(seed)
        if scale is None:
            scale = math.sqrt(2.0 / (len(words) + dim)) if words else 0.1
        return cls(words, rng.normal(0.0, scale, size=(len(words), dim)))

    @property
    def dim(self) -> int:
        return self.vectors.shape[1]

    def __len__(self) -> int:
        return len(self.words)

    def __contains__(self, word: str) -> bool:
        return word in self.index

    def vector(self, word: str) -> np.ndarray:
        if word not in self.index:
            raise KeyError(f"word not in embedding vocabulary: {word!r}")
        return self.vectors[self.index[word]]

    def similarity(self, a: str, b: str) -> float:
        return cosine_similarity(self.vector(a), self.vector(b))

    def _unit(self) -> np.ndarray:
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        return self.vectors / np.where(norms == 0, 1.0, norms)

    def most_similar(self, word: Optional[str] = None,
                     vector: Optional[np.ndarray] = None, topn: int = 5,
                     exclude: Iterable[str] = ()) -> List[Tuple[str, float]]:
        if vector is None:
            if word is None:
                raise ValueError("pass either word or vector")
            vector = self.vector(word)
            exclude = set(exclude) | {word}
        vector = np.asarray(vector, dtype=np.float64)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return []
        scores = self._unit() @ (vector / norm)
        order = np.argsort(-scores)
        out: List[Tuple[str, float]] = []
        excluded = set(exclude)
        for idx in order:
            w = self.words[int(idx)]
            if w in excluded:
                continue
            out.append((w, float(scores[int(idx)])))
            if len(out) >= topn:
                break
        return out

    def analogy(self, a: str, b: str, c: str,
                topn: int = 5) -> List[Tuple[str, float]]:
        """``a : b :: c : ?``  ->  nearest neighbours of ``b - a + c``."""
        target = self.vector(b) - self.vector(a) + self.vector(c)
        return self.most_similar(vector=target, topn=topn, exclude={a, b, c})

    def normalized(self) -> "EmbeddingMatrix":
        return EmbeddingMatrix(self.words, self._unit())


def cooccurrence_matrix(tokenized: Sequence[Sequence[str]],
                        vocab: Vocabulary, window: int = 2) -> np.ndarray:
    """Symmetric word co-occurrence counts within a sliding window."""
    if window < 1:
        raise ValueError("window must be >= 1")
    size = len(vocab)
    matrix = np.zeros((size, size), dtype=np.float64)
    for tokens in tokenized:
        ids = [vocab.stoi[t] for t in tokens if t in vocab.stoi]
        for i, center in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    matrix[center, ids[j]] += 1.0
    return matrix


def ppmi_matrix(cooccurrence: np.ndarray) -> np.ndarray:
    """Positive pointwise mutual information of a co-occurrence matrix."""
    total = cooccurrence.sum()
    if total == 0:
        return np.zeros_like(cooccurrence, dtype=np.float64)
    row = cooccurrence.sum(axis=1, keepdims=True)
    col = cooccurrence.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cooccurrence * total) / np.maximum(row @ col, 1e-12))
    pmi[cooccurrence == 0] = 0.0
    return np.maximum(pmi, 0.0)


def train_cooccurrence_embeddings(
        tokenized: Sequence[Sequence[str]], dim: int = 32, window: int = 2,
        min_freq: int = 1, max_vocab: Optional[int] = None
) -> Tuple[Vocabulary, EmbeddingMatrix]:
    """Classic count-based embeddings: co-occurrence -> PPMI -> truncated SVD.

    The embedding of a word is ``U_d * sqrt(S_d)`` from the SVD of the PPMI
    matrix (Levy & Goldberg's view of word2vec as implicit matrix
    factorisation).  Fully deterministic -- no sampling involved.
    """
    vocab = Vocabulary.build(tokenized, min_freq=min_freq,
                             max_size=max_vocab, specials=())
    if len(vocab) == 0:
        raise ValueError("empty vocabulary: check min_freq / corpus")
    cooc = cooccurrence_matrix(tokenized, vocab, window=window)
    ppmi = ppmi_matrix(cooc)
    dim = min(dim, len(vocab))
    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    vectors = u[:, :dim] * np.sqrt(s[:dim])
    if vectors.shape[1] < dim:  # pragma: no cover - svd always wide enough
        vectors = np.pad(vectors, ((0, 0), (0, dim - vectors.shape[1])))
    return vocab, EmbeddingMatrix(vocab.itos, vectors)


# ---------------------------------------------------------------------------
# N-gram language model
# ---------------------------------------------------------------------------

class NGramLanguageModel:
    """Add-k smoothed n-gram language model over word tokens.

    ``fit`` accepts raw strings or pre-tokenised sentences.  Sentences are
    padded with ``n-1`` BOS tokens and one EOS; perplexity is computed over
    the real tokens plus EOS (BOS padding is never scored).
    """

    def __init__(self, n: int = 2, k: float = 0.1):
        if n < 1:
            raise ValueError("n must be >= 1")
        if k <= 0:
            raise ValueError("smoothing k must be > 0")
        self.n, self.k = n, float(k)
        self.vocab: Optional[Vocabulary] = None
        self.context_counts: Counter = Counter()
        self.ngram_counts: Counter = Counter()

    def _tokenize(self, sentence) -> List[str]:
        if isinstance(sentence, str):
            return tokenize_words(sentence)
        return list(sentence)

    def fit(self, sentences: Iterable) -> "NGramLanguageModel":
        tokenized = [self._tokenize(s) for s in sentences]
        if not tokenized or all(not t for t in tokenized):
            raise ValueError("cannot fit language model on an empty corpus")
        self.vocab = Vocabulary.build(tokenized)
        self.context_counts = Counter()
        self.ngram_counts = Counter()
        for tokens in tokenized:
            padded = [BOS] * (self.n - 1) + tokens + [EOS]
            for gram in ngrams(padded, self.n):
                self.ngram_counts[gram] += 1
                self.context_counts[gram[:-1]] += 1
        return self

    def _require_fit(self) -> Vocabulary:
        if self.vocab is None:
            raise RuntimeError("language model is not fitted yet")
        return self.vocab

    def _normalise_word(self, word: str) -> str:
        vocab = self._require_fit()
        return word if word in vocab.stoi else UNK

    def prob(self, word: str, context: Sequence[str] = ()) -> float:
        """Smoothed P(word | context); context is truncated/padded to n-1."""
        vocab = self._require_fit()
        ctx = [self._normalise_word(w) for w in context][-(self.n - 1):] \
            if self.n > 1 else []
        ctx = [BOS] * (self.n - 1 - len(ctx)) + ctx
        word = self._normalise_word(word)
        count = self.ngram_counts.get(tuple(ctx) + (word,), 0)
        context_count = self.context_counts.get(tuple(ctx), 0)
        return (count + self.k) / (context_count + self.k * len(vocab))

    def log_prob(self, sentence) -> float:
        tokens = self._tokenize(sentence)
        padded = [BOS] * (self.n - 1) + tokens + [EOS]
        total = 0.0
        for i in range(self.n - 1, len(padded)):
            context = padded[i - (self.n - 1):i] if self.n > 1 else []
            total += math.log(self.prob(padded[i], context))
        return total

    def perplexity(self, sentences: Iterable) -> float:
        """exp(-mean log prob) over all scored tokens of all sentences."""
        total_log, total_tokens = 0.0, 0
        for sentence in sentences:
            tokens = self._tokenize(sentence)
            total_log += self.log_prob(tokens)
            total_tokens += len(tokens) + 1  # + EOS
        if total_tokens == 0:
            raise ValueError("no tokens to score")
        return math.exp(-total_log / total_tokens)

    def distribution(self, context: Sequence[str] = ()) -> Dict[str, float]:
        vocab = self._require_fit()
        return {w: self.prob(w, context) for w in vocab.itos}

    def generate(self, max_len: int = 20, seed: Optional[int] = None,
                 greedy: bool = False,
                 start: Sequence[str] = ()) -> List[str]:
        """Generate tokens until EOS or ``max_len`` (sampling or greedy)."""
        vocab = self._require_fit()
        rng = random.Random(seed)
        context: List[str] = [BOS] * (self.n - 1) + list(start)
        out: List[str] = list(start)
        candidates = [w for w in vocab.itos if w not in (PAD, BOS)]
        for _ in range(max_len):
            ctx = context[-(self.n - 1):] if self.n > 1 else []
            probs = np.array([self.prob(w, ctx) for w in candidates])
            probs = probs / probs.sum()
            if greedy:
                nxt = candidates[int(np.argmax(probs))]
            else:
                nxt = rng.choices(candidates, weights=probs.tolist())[0]
            if nxt == EOS:
                break
            if nxt != UNK:
                out.append(nxt)
            context.append(nxt)
        return out


# ---------------------------------------------------------------------------
# Seq2seq basics (RNN encoder-decoder with attention)
# ---------------------------------------------------------------------------

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x = np.asarray(x, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def scaled_dot_product_attention(query: np.ndarray, keys: np.ndarray,
                                 values: np.ndarray,
                                 mask: Optional[np.ndarray] = None
                                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V for one query.

    ``query``: (d,), ``keys``/``values``: (seq, d).  ``mask`` entries of 0
    mark positions that must receive zero attention weight.
    Returns ``(context vector, attention weights)``.
    """
    query = np.asarray(query, dtype=np.float64)
    keys = np.asarray(keys, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    scores = keys @ query / math.sqrt(keys.shape[1])
    if mask is not None:
        scores = np.where(np.asarray(mask) == 0, -1e30, scores)
    weights = softmax(scores)
    return weights @ values, weights


class EncoderDecoderAttention:
    """Minimal RNN seq2seq model with attention (forward pass only).

    The encoder is a tanh RNN over source embeddings.  At each decoder step
    an attention distribution over encoder states produces a context vector;
    the decoder RNN consumes ``[target embedding; context]`` and a linear
    head over ``[decoder state; context]`` emits vocabulary logits.
    ``attention="bahdanau"`` uses additive attention, ``"dot"`` uses scaled
    dot-product attention.  Weights are seeded-random (this class teaches /
    exercises the mechanics; it is not a trained translator).
    """

    def __init__(self, src_vocab_size: int, tgt_vocab_size: int,
                 emb_dim: int = 16, hidden_dim: int = 32,
                 attention: str = "bahdanau", seed: int = 0):
        if attention not in ("bahdanau", "dot"):
            raise ValueError("attention must be 'bahdanau' or 'dot'")
        self.src_vocab_size, self.tgt_vocab_size = src_vocab_size, tgt_vocab_size
        self.emb_dim, self.hidden_dim = emb_dim, hidden_dim
        self.attention = attention
        rng = np.random.default_rng(seed)

        def init(*shape):
            scale = math.sqrt(2.0 / (shape[0] + shape[1]))
            return rng.normal(0.0, scale, size=shape)

        self.src_embedding = init(src_vocab_size, emb_dim)
        self.tgt_embedding = init(tgt_vocab_size, emb_dim)
        # Encoder RNN
        self.enc_Wxh = init(emb_dim, hidden_dim)
        self.enc_Whh = init(hidden_dim, hidden_dim)
        self.enc_bh = np.zeros(hidden_dim)
        # Bahdanau attention parameters
        self.att_W1 = init(hidden_dim, hidden_dim)
        self.att_W2 = init(hidden_dim, hidden_dim)
        self.att_v = rng.normal(0.0, 0.1, size=hidden_dim)
        # Decoder RNN: input = [embedding; context]
        self.dec_Wxh = init(emb_dim + hidden_dim, hidden_dim)
        self.dec_Whh = init(hidden_dim, hidden_dim)
        self.dec_bh = np.zeros(hidden_dim)
        # Output head over [decoder state; context]
        self.out_W = init(2 * hidden_dim, tgt_vocab_size)
        self.out_b = np.zeros(tgt_vocab_size)

    def parameter_count(self) -> int:
        return int(sum(v.size for v in vars(self).values()
                       if isinstance(v, np.ndarray)))

    def encode(self, src_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Run the encoder; returns (all hidden states, final state)."""
        h = np.zeros(self.hidden_dim)
        states = []
        for token_id in src_ids:
            x = self.src_embedding[int(token_id)]
            h = np.tanh(x @ self.enc_Wxh + h @ self.enc_Whh + self.enc_bh)
            states.append(h.copy())
        if not states:
            states = [h.copy()]
        return np.array(states), h

    def _attend(self, dec_h: np.ndarray, enc_states: np.ndarray,
                mask: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, np.ndarray]:
        if self.attention == "dot":
            return scaled_dot_product_attention(dec_h, enc_states, enc_states,
                                                mask=mask)
        energy = np.tanh(enc_states @ self.att_W1 + dec_h @ self.att_W2)
        scores = energy @ self.att_v
        if mask is not None:
            scores = np.where(np.asarray(mask) == 0, -1e30, scores)
        weights = softmax(scores)
        return weights @ enc_states, weights

    def decode_step(self, token_id: int, dec_h: np.ndarray,
                    enc_states: np.ndarray,
                    mask: Optional[np.ndarray] = None
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One decoder step -> (logits, new hidden state, attention weights)."""
        context, weights = self._attend(dec_h, enc_states, mask=mask)
        x = np.concatenate([self.tgt_embedding[int(token_id)], context])
        dec_h = np.tanh(x @ self.dec_Wxh + dec_h @ self.dec_Whh + self.dec_bh)
        logits = np.concatenate([dec_h, context]) @ self.out_W + self.out_b
        return logits, dec_h, weights

    def forward(self, src_ids: Sequence[int], tgt_ids: Sequence[int],
                src_mask: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, np.ndarray]:
        """Teacher-forced forward pass.

        ``tgt_ids`` are the decoder *inputs* (typically ``[BOS] + target``);
        returns ``(logits, attentions)`` with shapes
        ``(len(tgt_ids), tgt_vocab_size)`` and
        ``(len(tgt_ids), len(src_ids))``.
        """
        enc_states, dec_h = self.encode(src_ids)
        all_logits, all_attn = [], []
        for token_id in tgt_ids:
            logits, dec_h, weights = self.decode_step(
                int(token_id), dec_h, enc_states, mask=src_mask)
            all_logits.append(logits)
            all_attn.append(weights)
        return np.array(all_logits), np.array(all_attn)

    __call__ = forward

    def greedy_decode(self, src_ids: Sequence[int], bos_id: int, eos_id: int,
                      max_len: int = 20) -> List[int]:
        """Greedily decode from BOS until EOS or ``max_len`` tokens."""
        enc_states, dec_h = self.encode(src_ids)
        token, out = bos_id, []
        for _ in range(max_len):
            logits, dec_h, _ = self.decode_step(token, dec_h, enc_states)
            token = int(np.argmax(logits))
            if token == eos_id:
                break
            out.append(token)
        return out

    def sequence_loss(self, src_ids: Sequence[int],
                      tgt_ids: Sequence[int]) -> float:
        """Mean cross-entropy of predicting ``tgt_ids[1:]`` from ``tgt_ids[:-1]``."""
        if len(tgt_ids) < 2:
            raise ValueError("need at least 2 target ids (input + label)")
        logits, _ = self.forward(src_ids, tgt_ids[:-1])
        log_probs = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        labels = np.asarray(tgt_ids[1:])
        return float(-np.mean(log_probs[np.arange(len(labels)), labels]))


# ---------------------------------------------------------------------------
# Corpora: Arabic demo + deterministic synthetic English
# ---------------------------------------------------------------------------

#: Small hand-written Arabic demo corpus (original sentences, MSA).
ARABIC_DEMO_CORPUS: List[str] = [
    "العلم نور والجهل ظلام",
    "من جد وجد ومن زرع حصد",
    "الكتاب خير صديق في الزمان",
    "اللغة العربية لغة غنية بالمفردات والتراكيب",
    "يدرس الطالب النحو والصرف في المدرسة",
    "قرأت كتابا مفيدا عن تاريخ الأندلس",
    "الذكاء الاصطناعي يغير طريقة تعلمنا وعملنا",
    "تعالج الحواسيب اللغة الطبيعية بأساليب إحصائية وعصبية",
    "الترجمة الآلية تحتاج إلى نماذج لغوية قوية",
    "يكتب الباحث مقالا عن معالجة اللغة العربية",
    "المكتبة مليئة بالكتب القديمة والحديثة",
    "يسافر الطلاب إلى الجامعة كل صباح",
    "الشمس تشرق من الشرق وتغرب في الغرب",
    "الماء سر الحياة على كوكب الأرض",
    "الرياضة مفيدة للجسم والعقل معا",
    "تعلم البرمجة يفتح أبوابا كثيرة في سوق العمل",
    "البيانات الكبيرة تساعد الشركات على اتخاذ القرار",
    "النموذج اللغوي يتنبأ بالكلمة التالية في الجملة",
    "التضمينات تمثل الكلمات في فضاء متجهي",
    "الانتباه آلية مهمة في نماذج المحولات الحديثة",
    "أكل الولد التفاحة الحمراء في الحديقة",
    "شربت القهوة العربية مع الأصدقاء مساء",
    "المعلم يشرح الدرس بوضوح وصبر",
    "الطالب المجتهد يراجع دروسه كل يوم",
]

_TOPICS = {
    "science": {
        "subjects": ["the scientist", "the researcher", "the engineer",
                     "the student", "the professor"],
        "verbs": ["studies", "measures", "builds", "tests", "observes"],
        "objects": ["the data", "the model", "the experiment",
                    "the signal", "the system", "the network"],
        "places": ["in the laboratory", "at the university",
                   "in the library", "at the institute"],
    },
    "nature": {
        "subjects": ["the river", "the forest", "the mountain",
                     "the ocean", "the garden"],
        "verbs": ["flows", "grows", "shines", "changes", "rests"],
        "objects": ["under the sun", "near the village", "across the valley",
                    "beside the road", "under the moon"],
        "places": ["in spring", "in summer", "in autumn", "in winter"],
    },
    "city": {
        "subjects": ["the teacher", "the baker", "the driver",
                     "the artist", "the merchant"],
        "verbs": ["visits", "opens", "crosses", "paints", "sells"],
        "objects": ["the market", "the museum", "the bridge",
                    "the bakery", "the station"],
        "places": ["in the morning", "in the evening", "every day",
                   "on friday"],
    },
}


def generate_corpus(n_sentences: int = 300, seed: int = 42) -> List[str]:
    """Deterministic template-generated English corpus (3 topic clusters).

    The topic structure gives TF-IDF / embeddings something real to find:
    words from the same topic co-occur, words across topics rarely do.
    """
    rng = random.Random(seed)
    topics = sorted(_TOPICS)
    sentences = []
    for _ in range(n_sentences):
        topic = _TOPICS[rng.choice(topics)]
        sentences.append(" ".join([
            rng.choice(topic["subjects"]),
            rng.choice(topic["verbs"]),
            rng.choice(topic["objects"]),
            rng.choice(topic["places"]),
        ]))
    return sentences


# ---------------------------------------------------------------------------
# Benchmark: train/evaluate everything, save measured results as JSON
# ---------------------------------------------------------------------------

def run_benchmark(seed: int = 42, output_path: Optional[str] = None) -> dict:
    """Train/evaluate every component; optionally write results JSON.

    Every number in the returned dict is measured in this run (labelled as
    such); nothing is hard-coded.  The corpus is the deterministic
    generated English corpus plus the built-in Arabic demo corpus.
    """
    english = generate_corpus(n_sentences=300, seed=seed)
    arabic = list(ARABIC_DEMO_CORPUS)
    rng = random.Random(seed)
    shuffled = english[:]
    rng.shuffle(shuffled)
    train, test = shuffled[:240], shuffled[240:]

    # Tokenizers -----------------------------------------------------------
    word_tok = WordTokenizer().fit(english + arabic)
    char_tok = CharTokenizer().fit(english + arabic)
    bpe = BPETokenizer().train(english + arabic, num_merges=120)
    sample = "the scientist studies the data in the laboratory"
    arabic_sample = "النموذج اللغوي يتنبأ بالكلمة التالية"

    # Vectorizers ----------------------------------------------------------
    count_vec = CountVectorizer(ngram_range=(1, 2), min_df=2)
    counts = count_vec.fit_transform(english)
    tfidf_vec = TfidfVectorizer(ngram_range=(1, 1), min_df=2)
    tfidf = tfidf_vec.fit_transform(english)
    sim = pairwise_cosine(tfidf)
    # Mean similarity of a document to its 5 nearest neighbours.
    np.fill_diagonal(sim, -1.0)
    top5 = np.sort(sim, axis=1)[:, -5:]
    arabic_tfidf = TfidfVectorizer().fit(arabic)
    arabic_matrix = arabic_tfidf.transform(arabic)

    # Embeddings -----------------------------------------------------------
    tokenized = [tokenize_words(s) for s in english]
    vocab, embeddings = train_cooccurrence_embeddings(
        tokenized, dim=24, window=3, min_freq=2)
    neighbours = {}
    for probe in ("scientist", "river", "market", "model"):
        if probe in embeddings:
            neighbours[probe] = [
                [w, round(score, 4)]
                for w, score in embeddings.most_similar(probe, topn=5)
            ]
    same_topic = embeddings.similarity("scientist", "researcher") \
        if "scientist" in embeddings and "researcher" in embeddings else None
    cross_topic = embeddings.similarity("scientist", "river") \
        if "scientist" in embeddings and "river" in embeddings else None

    # Language model -------------------------------------------------------
    lm_results = {}
    for n in (1, 2, 3):
        lm = NGramLanguageModel(n=n, k=0.1).fit(train)
        lm_results[f"{n}gram"] = {
            "vocab_size": len(lm.vocab),
            "train_perplexity": round(lm.perplexity(train), 4),
            "test_perplexity": round(lm.perplexity(test), 4),
            "sample_generation": " ".join(lm.generate(max_len=12, seed=seed)),
        }
    arabic_lm = NGramLanguageModel(n=2, k=0.1).fit(arabic)
    lm_results["arabic_bigram"] = {
        "vocab_size": len(arabic_lm.vocab),
        "train_perplexity": round(arabic_lm.perplexity(arabic), 4),
        "sample_generation": " ".join(arabic_lm.generate(max_len=8, seed=seed)),
    }

    # Seq2seq --------------------------------------------------------------
    src_tok = WordTokenizer().fit(english)
    tgt_tok = WordTokenizer().fit(arabic)
    model = EncoderDecoderAttention(
        src_tok.vocab_size, tgt_tok.vocab_size,
        emb_dim=16, hidden_dim=32, attention="bahdanau", seed=seed)
    src_ids = src_tok.encode(sample, add_eos=True)
    tgt_ids = tgt_tok.encode(arabic_sample, add_bos=True, add_eos=True)
    logits, attentions = model.forward(src_ids, tgt_ids[:-1])
    greedy = model.greedy_decode(
        src_ids, bos_id=tgt_tok.vocab.bos_id,
        eos_id=tgt_tok.vocab.eos_id, max_len=10)

    results = {
        "label": "measured",
        "description": (
            "NLP benchmark measured in-run on the deterministic generated "
            "English corpus (300 sentences, seed fixed) plus the built-in "
            "Arabic demo corpus (24 sentences). All values are computed by "
            "mlfw.nlp.run_benchmark; none are hard-coded."),
        "seed": seed,
        "corpus": {
            "english_sentences": len(english),
            "arabic_sentences": len(arabic),
            "train_sentences": len(train),
            "test_sentences": len(test),
        },
        "tokenizers": {
            "word_vocab_size": word_tok.vocab_size,
            "char_vocab_size": char_tok.vocab_size,
            "bpe_vocab_size": bpe.vocab_size,
            "bpe_merges_learned": len(bpe.merges),
            "bpe_sample_tokens": bpe.tokenize(sample),
            "bpe_arabic_tokens": bpe.tokenize(arabic_sample),
            "bpe_roundtrip_ok": bpe.decode(bpe.encode(sample)) == sample,
        },
        "arabic_normalization_examples": {
            "إِنَّ الْعِلْمَ نُورٌ": normalize_arabic("إِنَّ الْعِلْمَ نُورٌ"),
            "المدرسةُ الكبيرةُ": normalize_arabic("المدرسةُ الكبيرةُ"),
            "سنة ٢٠٢٦": normalize_arabic("سنة ٢٠٢٦"),
            "الكتـــاب": normalize_arabic("الكتـــاب"),
        },
        "vectorizers": {
            "count_matrix_shape": list(counts.shape),
            "count_features": len(count_vec.get_feature_names()),
            "tfidf_matrix_shape": list(tfidf.shape),
            "tfidf_row_l2_norm_mean": round(
                float(np.linalg.norm(tfidf, axis=1).mean()), 4),
            "tfidf_top5_neighbour_cosine_mean": round(float(top5.mean()), 4),
            "arabic_tfidf_shape": list(arabic_matrix.shape),
        },
        "embeddings": {
            "method": "co-occurrence -> PPMI -> truncated SVD",
            "vocab_size": len(embeddings),
            "dim": embeddings.dim,
            "nearest_neighbours": neighbours,
            "similarity_scientist_researcher": (
                round(same_topic, 4) if same_topic is not None else None),
            "similarity_scientist_river": (
                round(cross_topic, 4) if cross_topic is not None else None),
        },
        "language_model": lm_results,
        "seq2seq": {
            "attention": "bahdanau",
            "src_vocab_size": src_tok.vocab_size,
            "tgt_vocab_size": tgt_tok.vocab_size,
            "parameter_count": model.parameter_count(),
            "logits_shape": list(logits.shape),
            "attention_shape": list(attentions.shape),
            "attention_row_sum_min": round(float(attentions.sum(axis=1).min()), 6),
            "attention_row_sum_max": round(float(attentions.sum(axis=1).max()), 6),
            "teacher_forced_loss_untrained": round(
                model.sequence_loss(src_ids, tgt_ids), 4),
            "greedy_decode_ids_untrained": greedy,
            "note": "weights are seeded-random; loss/decode exercise the "
                    "mechanics, they are not a trained translator",
        },
    }
    if output_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)),
                    exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)
    return results


def _default_results_path() -> str:
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(package_root, "results", "nlp_benchmark.json")


if __name__ == "__main__":
    path = _default_results_path()
    outcome = run_benchmark(output_path=path)
    print(f"wrote {path}")
    print(json.dumps(outcome["language_model"], ensure_ascii=False, indent=2))
