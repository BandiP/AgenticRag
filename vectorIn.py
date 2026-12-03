
from typing import Any, Dict, List, Optional

class vectorIn:
    def __init__(self, distance_metric="cosine", embedding_fn=None):
        self.vectors: List[List[float]] = []
        self.documents: List[Dict[str, Any]] = []
        self._vector_dim: Optional[int] = None
        if distance_metric not in ("cosine", "euclidean"):
            raise ValueError("distance_metric must be 'cosine' or 'euclidean'")
        self._distance_metric = distance_metric
        self._embedding_fn = embedding_fn

    def add_document(self, document):
        if not self._embedding_fn:
            raise ValueError("Embedding function not provided during initialization.")
        if not isinstance(document, dict):
            raise TypeError("Document must be a dictionary.")
        if "content" not in document:
            raise ValueError("Document dictionary must contain a 'content' key.")
        if not isinstance(document["content"], str):
            raise TypeError("Document 'content' must be a string.")

        vector = self._embedding_fn(document["content"])
        self.add_vector(vector, document)

    def add_documents(self, documents):
        if not self._embedding_fn:
            raise ValueError("Embedding function not provided during initialization.")
        if not isinstance(documents, list):
            raise TypeError("Documents must be a list of dictionaries.")

        contents = []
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
            contents.append(document["content"])

        if contents:
            vectors = self._embedding_fn(contents)
            for vector, document in zip(vectors, documents):
                self.add_vector(vector, document)

    def add_vector(self, vector, document):
        if not isinstance(vector, list) or not all(
            isinstance(value, (int, float)) for value in vector
        ):
            raise TypeError("Vector must be a list of numbers.")
        if not isinstance(document, dict) or "content" not in document:
            raise ValueError("Document dictionary must contain a 'content' key.")

        if not self.vectors:
            self._vector_dim = len(vector)
        elif len(vector) != self._vector_dim:
            raise ValueError(
                f"Inconsistent vector dimension. Expected {self._vector_dim}, "
                f"got {len(vector)}"
            )

        self.vectors.append(list(vector))
        self.documents.append(document)

    def search(self, query, k=1):
        if not self.vectors:
            return []

        if isinstance(query, str):
            if not self._embedding_fn:
                raise ValueError("Embedding function not provided for string query.")
            query_vector = self._embedding_fn(query)
        elif isinstance(query, list) and all(
            isinstance(value, (int, float)) for value in query
        ):
            query_vector = query
        else:
            raise TypeError("Query must be either a string or a list of numbers.")

        if len(query_vector) != self._vector_dim:
            raise ValueError(
                f"Query vector dimension mismatch. Expected {self._vector_dim}, "
                f"got {len(query_vector)}"
            )
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        distance_fn = (
            self._cosine_distance
            if self._distance_metric == "cosine"
            else self._euclidean_distance
        )
        distances = [
            (distance_fn(query_vector, vector), document)
            for vector, document in zip(self.vectors, self.documents)
        ]
        distances.sort(key=lambda item: item[0])
        return [(document, distance) for distance, document in distances[:k]]

    def _euclidean_distance(self, vec1, vec2):
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec1, vec2)))

    def _dot_product(self, vec1, vec2):
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")
        return sum(a * b for a, b in zip(vec1, vec2))

    def _magnitude(self, vec):
        return math.sqrt(sum(value * value for value in vec))

    def _cosine_distance(self, vec1, vec2):
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have the same dimension")
        magnitude1 = self._magnitude(vec1)
        magnitude2 = self._magnitude(vec2)
        if magnitude1 == 0 and magnitude2 == 0:
            return 0.0
        if magnitude1 == 0 or magnitude2 == 0:
            return 1.0
        similarity = self._dot_product(vec1, vec2) / (magnitude1 * magnitude2)
        similarity = max(-1.0, min(1.0, similarity))
        return 1.0 - similarity

    def __len__(self):
        return len(self.vectors)

    def __repr__(self):
        has_embedding_fn = "Yes" if self._embedding_fn else "No"
        return (
            f"VectorIndex(count={len(self)}, dim={self._vector_dim}, "
            f"metric='{self._distance_metric}', "
            f"has_embedding_fn='{has_embedding_fn}')"
        )

