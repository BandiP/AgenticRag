from SearchIndex import SearchIndex

class Retriever:
    def __init__(self, *indexes: SearchIndex):
        if not indexes:
            raise ValueError("At least one index must be provided")
        self._indexes = list(indexes)

    def add_document(self, document):
        for index in self._indexes:
            index.add_document(document)

    def add_documents(self, documents):
        for index in self._indexes:
            index.add_documents(documents)

    def search(self, query_text, k=1, k_rrf=60):
        if not isinstance(query_text, str):
            raise TypeError("Query text must be a string.")
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        if k_rrf < 0:
            raise ValueError("k_rrf must be non-negative.")

        all_results = [
            index.search(query_text, k=k * 5) for index in self._indexes
        ]
        document_ranks = {}
        for index_number, results in enumerate(all_results):
            for rank, (document, _) in enumerate(results):
                document_id = id(document)
                if document_id not in document_ranks:
                    document_ranks[document_id] = {
                        "document": document,
                        "ranks": [float("inf")] * len(self._indexes),
                    }
                document_ranks[document_id]["ranks"][index_number] = rank + 1

        scored_documents = []
        for entry in document_ranks.values():
            score = sum(
                1.0 / (k_rrf + rank)
                for rank in entry["ranks"]
                if rank != float("inf")
            )
            if score > 0:
                scored_documents.append((entry["document"], score))

        scored_documents.sort(key=lambda item: item[1], reverse=True)
        return scored_documents[:k]
