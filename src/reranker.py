
from sentence_transformers import CrossEncoder

from src.config import settings
from src.hybrid import hybrid_search


_reranker_model = None


def get_reranker_model():
    """Load the CrossEncoder once and reuse it."""

    global _reranker_model

    if _reranker_model is None:
        print(f"Loading reranker: {settings.reranker_model}")
        _reranker_model = CrossEncoder(settings.reranker_model)

    return _reranker_model


def rerank_results(
    question: str,
    candidates: list[dict] | None = None,
    top_k: int = 5,
    candidate_k: int = 20,
    retrieval_query: str | None = None,
) -> list[dict]:
    """Retrieve with expanded queries, then rerank against the original question."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than zero.")

    if candidates is None:
        candidates = hybrid_search(
            question,
            candidate_k=candidate_k,
            expanded_query=retrieval_query,
        )

    if not candidates:
        return []

    # Always rank against the user's original question.
    rerank_query = question.strip()

    model = get_reranker_model()

    pairs = [
        (rerank_query, candidate["text"])
        for candidate in candidates
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    scored_results = []

    for hybrid_rank, (candidate, score) in enumerate(
        zip(candidates, scores),
        start=1,
    ):
        result = candidate.copy()
        result["hybrid_rank"] = hybrid_rank
        result["reranker_score"] = float(score)
        scored_results.append(result)

    reranked_results = sorted(
        scored_results,
        key=lambda result: result["reranker_score"],
        reverse=True,
    )

    for reranker_rank, result in enumerate(
        reranked_results,
        start=1,
    ):
        result["reranker_rank"] = reranker_rank

    return reranked_results[:top_k]
