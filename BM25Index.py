
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple
import math
from collections import Counter

class BM25Index:
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
    ):
        self.documents: List[Dict[str, Any]] = []
        self._corpus_tokens: List[List[str]] = []
        self._doc_len: List[int] = []
        self._doc_freqs: Dict[str, int] = {}
        self._avg_doc_len = 0.0
        self._idf: Dict[str, float] = {}
        self._index_built = False
        self.k1 = k1
        self.b = b
        self._tokenizer = tokenizer if tokenizer else self._default_tokenizer

    def _default_tokenizer(self, text):
        return [token for token in re.split(r"\W+", text.lower()) if token]

    def _update_stats_add(self, tokens):
        self._doc_len.append(len(tokens))
        seen = set()
        for token in tokens:
            if token not seen:
                self._doc_freqs[token] = self._doc_freqs.get(token, 0) + 1
                seen.add(token)
        self._index_built = False

    def _build_index(self):
        if not self.documents:
            self._avg_doc_len = 0.0
            self._idf = {}
            self._index_built = True
            return
        self._avg_doc_len = sum(self._doc_len) / len(self.documents)
        document_count = len(self.documents)
        self._idf = {
            term: math.log(((document_count - freq + 0.5) / (freq + 0.5)) + 1)
            for term, freq in self._doc_freqs.items()
        }
        self._index_built = True

    def add_document(self, document):
        if not isinstance(document, dict):
            raise TypeError("Document must be a dictionary.")
        if "content" not in document:
            raise ValueError("Document dictionary must contain a 'content' key.")
        if not isinstance(document["content"], str):
            raise TypeError("Document 'content' must be a string.")

        tokens = self._tokenizer(document["content"])
        self.documents.append(document)
        self._corpus_tokens.append(tokens)
        self._update_stats_add(tokens)

    def add_documents(self, documents):
        if not isinstance(documents, list):
            raise TypeError("Documents must be a list of dictionaries.")
        for i, document in enumerate(documents):
            if not isinstance(document, dict):
                raise TypeError(f"Document at index {i} must be a dictionary.")
            if "content" not in document:
                raise ValueError(
                    f"Document at index {i} must contain a 'content' key."
                )
            if not isinstance(document["content"], str):
                raise TypeError(
                    f"Document 'content' at index {i} must be a string."
                )
            tokens = self._tokenizer(document["content"])
            self.documents.append(document)
            self._corpus_tokens.append(tokens)
            self._update_stats_add(tokens)

    def _compute_bm25_score(self, query_tokens, doc_index):
        score = 0.0
        term_counts = Counter(self._corpus_tokens[doc_index])
        doc_length = self._doc_len[doc_index]
        for token in query_tokens:
            if token not in self._idf:
                continue
            term_freq = term_counts.get(token, 0)
            numerator = self._idf[token] * term_freq * (self.k1 + 1)
            denominator = term_freq + self.k1 * (
                1 - self.b + self.b * (doc_length / self._avg_doc_len)
            )
            score += numerator / (denominator + 1e-9)
        return score

    def search(self, query, k=1, score_normalization_factor=0.1):
        if not isinstance(query, str):
            raise TypeError("Query must be a string for BM25Index.")
        if not self.documents:
            return []
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if not self._index_built:
            self._build_index()
        if self._avg_doc_len == 0:
            return []

        query_tokens = self._tokenizer(query)
        if not query_tokens:
            return []

        raw_scores = []
        for i, document in enumerate(self.documents):
            raw_score = self._compute_bm25_score(query_tokens, i)
            if raw_score > 1e-9:
                raw_scores.append((raw_score, document))
        raw_scores.sort(key=lambda item: item[0], reverse=True)

        results = [
            (document, math.exp(-score_normalization_factor * raw_score))
            for raw_score, document in raw_scores[:k]
        ]
        results.sort(key=lambda item: item[1])
        return results

    def __len__(self):
        return len(self.documents)

    def __repr__(self):
        return (
            f"BM25VectorStore(count={len(self)}, k1={self.k1}, b={self.b}, "
            f"index_built={self._index_built})"
        )

