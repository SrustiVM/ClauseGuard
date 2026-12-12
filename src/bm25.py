
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.config import settings


BM25_INDEX_PATH = settings.processed_data_dir / "bm25_index.pkl"

_bm25_model = None
_bm25_documents = None


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""

    return re.findall(r"\b\w+\b", text.lower())


def build_bm25_index(chunks: list) -> int:
    """Build and persist a BM25 keyword-search index."""

    global _bm25_model, _bm25_documents

    if not chunks:
        raise ValueError("No chunks provided for BM25 indexing.")

    tokenized_documents = [
        tokenize(chunk.page_content)
        for chunk in chunks
    ]

    bm25_model = BM25Okapi(tokenized_documents)

    documents = [
        {
            "chunk_id": chunk.metadata["chunk_id"],
            "text": chunk.page_content,
            "metadata": chunk.metadata,
        }
        for chunk in chunks
    ]

    settings.processed_data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    index_data = {
        "documents": documents,
        "tokenized_documents": tokenized_documents,
    }

    with open(BM25_INDEX_PATH, "wb") as file:
        pickle.dump(index_data, file)

    _bm25_model = bm25_model
    _bm25_documents = documents

    return len(documents)


def load_bm25_index():
    """Load the persisted BM25 index when needed."""

    global _bm25_model, _bm25_documents

    if _bm25_model is not None:
        return

    if not BM25_INDEX_PATH.exists():
        raise FileNotFoundError(
            "BM25 index not found. Build it first using build_bm25_index()."
        )

    with open(BM25_INDEX_PATH, "rb") as file:
        index_data = pickle.load(file)

    tokenized_documents = index_data["tokenized_documents"]

    _bm25_documents = index_data["documents"]
    _bm25_model = BM25Okapi(tokenized_documents)


def search_bm25(
    question: str,
    top_k: int | None = None,
) -> list[dict]:
    """Retrieve chunks using BM25 keyword relevance."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    load_bm25_index()

    query_tokens = tokenize(question)

    if not query_tokens:
        return []

    scores = _bm25_model.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    number_of_results = min(
        top_k or settings.top_k_bm25,
        len(ranked_indices),
    )

    results = []

    for index in ranked_indices[:number_of_results]:
        document = _bm25_documents[index]

        results.append({
            "chunk_id": document["chunk_id"],
            "text": document["text"],
            "metadata": document["metadata"],
            "bm25_score": float(scores[index]),
        })

    return results
