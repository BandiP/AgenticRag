
import re
from vectorIn import vectorIn
from BM25Index import BM25Index
from Retriever import Retriever
from pathlib import Path
from dotenv import load_dotenv
import voyageai

load_dotenv()
client = voyageai.Client()

#Sample Chuncking by section, you can do also Semantic chunking
def chunk_by_section(document_text):
    return re.split(r"\n## ", document_text)


def generate_embedding(chunks, model="voyage-3-large", input_type="query"):
    is_list = isinstance(chunks, list)
    input_values = chunks if is_list else [chunks]
    result = client.embed(input_values, model=model, input_type=input_type)
    return result.embeddings if is_list else result.embeddings[0]

def main():
    report_path = Path(__file__).with_name("report.md")
    text = report_path.read_text(encoding="utf-8")
    chunks = chunk_by_section(text)

    vector_index = vectorIn(embedding_fn=generate_embedding)
    bm25_index = BM25Index()
    retriever = Retriever(bm25_index, vector_index)

    retriever.add_documents([{"content": chunk} for chunk in chunks])
    results = retriever.search(
        "What is the main conclusion of the report?",
        k=3,
        k_rrf=60,
    )
    for document, score in results:
        print(
            f"Score: {score:.4f}, "
            f"Content: {document['content'][:200]}..."
        )


if __name__ == "__main__":
    main()
