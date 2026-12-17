"""An in-memory inverted index with TF-IDF ranking.

Example:
    index = InvertedIndex()
    index.add_document("trees.txt", text)
    index.build()
    for hit in index.search("binary tree", limit=5):
        print(hit.doc, hit.score)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from .tokenizer import tokenize


@dataclass(frozen=True)
class Posting:
    """One entry in a term's posting list."""

    doc: int
    term_frequency: int


@dataclass(frozen=True)
class SearchResult:
    doc: int
    score: float


@dataclass
class _Document:
    label: str
    text: str
    length: int


def _term_weight(term_frequency: int, idf: float) -> float:
    """Sublinear term frequency: the tenth occurrence counts far less than the second."""
    return (1.0 + math.log(term_frequency)) * idf


@dataclass
class InvertedIndex:
    """Maps terms to the documents that contain them and ranks queries with TF-IDF."""

    _postings: dict[str, list[Posting]] = field(default_factory=dict, init=False, repr=False)
    _documents: list[_Document] = field(default_factory=list, init=False, repr=False)
    _idf: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _norms: list[float] = field(default_factory=list, init=False, repr=False)
    _built: bool = field(default=False, init=False)

    # ---------------------------------------------------------------- indexing

    def add_document(self, label: str, text: str) -> int:
        """Index one document and return its id."""
        tokens = tokenize(text)
        doc_id = len(self._documents)
        self._documents.append(_Document(label=label, text=text, length=len(tokens)))

        frequencies: dict[str, int] = defaultdict(int)
        for token in tokens:
            frequencies[token] += 1

        for term, count in frequencies.items():
            self._postings.setdefault(term, []).append(Posting(doc_id, count))

        self._built = False
        return doc_id

    def build(self) -> None:
        """Compute idf values and document vector norms.

        Must run after the last document is added, and again after adding more.
        """
        document_count = len(self._documents)
        self._idf = {}
        self._norms = [0.0] * document_count

        for term, postings in self._postings.items():
            document_frequency = len(postings)
            # Smoothed idf: rare terms weigh more, and a term present in every
            # document still contributes a little instead of zero.
            term_idf = math.log((document_count + 1.0) / (document_frequency + 1.0)) + 1.0
            self._idf[term] = term_idf

            for posting in postings:
                weight = _term_weight(posting.term_frequency, term_idf)
                self._norms[posting.doc] += weight * weight

        self._norms = [math.sqrt(norm) for norm in self._norms]
        self._built = True

    # --------------------------------------------------------------- searching

    def search(self, query: str, limit: int = 10) -> list[SearchResult]:
        """Return up to ``limit`` documents containing every query term, best first.

        Documents must contain all the query terms (AND semantics). Scores are
        TF-IDF cosine similarities, so they are always between 0 and 1.
        """
        if not self._built or limit <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_frequencies: dict[str, int] = defaultdict(int)
        for token in query_tokens:
            query_frequencies[token] += 1

        scores: dict[int, float] = defaultdict(float)
        matched_terms: dict[int, int] = defaultdict(int)
        query_norm_squared = 0.0

        for term, query_frequency in query_frequencies.items():
            postings = self._postings.get(term)
            if postings is None:
                return []  # a missing term means no document can match

            term_idf = self._idf[term]
            query_weight = _term_weight(query_frequency, term_idf)
            query_norm_squared += query_weight * query_weight

            for posting in postings:
                document_weight = _term_weight(posting.term_frequency, term_idf)
                scores[posting.doc] += query_weight * document_weight
                matched_terms[posting.doc] += 1

        query_norm = math.sqrt(query_norm_squared)
        if query_norm <= 0.0:
            return []

        required_terms = len(query_frequencies)
        results = [
            SearchResult(doc=doc, score=score / (query_norm * self._norms[doc]))
            for doc, score in scores.items()
            if matched_terms[doc] == required_terms and self._norms[doc] > 0.0
        ]

        # Best score first; document id breaks ties so the order is stable.
        results.sort(key=lambda result: (-result.score, result.doc))
        return results[:limit]

    # ------------------------------------------------------------- inspection

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def term_count(self) -> int:
        return len(self._postings)

    @property
    def built(self) -> bool:
        return self._built

    def label(self, doc: int) -> str:
        return self._documents[doc].label

    def text(self, doc: int) -> str:
        return self._documents[doc].text

    def length(self, doc: int) -> int:
        return self._documents[doc].length

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    @staticmethod
    def make_snippet(text: str, query: str, width: int = 120) -> str:
        """Return a short window of ``text`` around the first query term."""
        lowered = text.lower()
        position = -1
        for term in tokenize(query):
            found = lowered.find(term)
            if found != -1 and (position == -1 or found < position):
                position = found

        if position == -1 or len(text) <= width:
            return text[:width]

        start = max(0, position - width // 3)
        while start > 0 and text[start - 1].isalnum():
            start += 1  # do not start in the middle of a word
        end = min(len(text), start + width)

        snippet = text[start:end]
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet += "..."
        return snippet
