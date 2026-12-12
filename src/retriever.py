
import chromadb
from sentence_transformers import SentenceTransformer

from src.config import settings


CHROMA_DIR = settings.processed_data_dir / "chroma_db"

_embedding_model = None


def get_embedding_model():
    """Load the embedding model once and reuse it."""

    global _embedding_model

    if _embedding_model is None:
        print(f"Loading embedding model: {settings.embedding_model}")
        _embedding_model = SentenceTransformer(settings.embedding_model)

    return _embedding_model


def get_chroma_collection(reset=False):
    """Connect to the persistent ChromaDB collection."""

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset:
        try:
            client.delete_collection(name=settings.chroma_collection)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


def build_dense_index(chunks: list, reset=False):
    """Create or update the persistent dense vector index."""

    if not chunks:
        raise ValueError("Cannot build an index from an empty chunk list.")

    collection = get_chroma_collection(reset=reset)
    model = get_embedding_model()

    batch_size = 64

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        documents = [chunk.page_content for chunk in batch]
        metadatas = [chunk.metadata for chunk in batch]
        ids = [chunk.metadata["chunk_id"] for chunk in batch]

        embeddings = model.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    return collection.count()


def search_dense(question: str, top_k=None) -> list[dict]:
    """Retrieve the most semantically similar chunks from ChromaDB."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    collection = get_chroma_collection()

    if collection.count() == 0:
        raise ValueError(
            "ChromaDB collection is empty. Build the dense index first."
        )

    model = get_embedding_model()

    if top_k is None:
        top_k = settings.top_k_dense

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_embedding = model.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]

        retrieved_chunks.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": distance,
            "similarity_score": 1 - distance,
        })

    return retrieved_chunks
