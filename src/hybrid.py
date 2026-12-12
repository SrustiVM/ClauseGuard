
from src.config import settings
from src.retriever import search_dense
from src.bm25 import search_bm25


def hybrid_search(
    question: str,
    top_k: int | None = None,
    candidate_k: int = 20,
    expanded_query: str | None = None,
) -> list[dict]:
    """
    Combine dense and BM25 retrieval results using RRF.

    When an expanded query is provided, retrieve using both the
    original and expanded queries.
    """

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    queries = [("original", question)]

    if (
        expanded_query
        and expanded_query.strip()
        and expanded_query.strip().lower() != question.strip().lower()
    ):
        queries.append(("expanded", expanded_query.strip()))

    fused_results = {}

    def add_results(results, retrieval_type, query_type):
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **result,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                    "original_dense_rank": None,
                    "original_bm25_rank": None,
                    "expanded_dense_rank": None,
                    "expanded_bm25_rank": None,
                    "rrf_score": 0.0,
                }

            item = fused_results[chunk_id]

            rank_key = f"{query_type}_{retrieval_type}_rank"

            item[rank_key] = rank

            if retrieval_type == "dense":
                if (
                    item["dense_rank"] is None
                    or rank < item["dense_rank"]
                ):
                    item["dense_rank"] = rank

                score = result["similarity_score"]

                if (
                    item["dense_score"] is None
                    or score > item["dense_score"]
                ):
                    item["dense_score"] = score

            else:
                if (
                    item["bm25_rank"] is None
                    or rank < item["bm25_rank"]
                ):
                    item["bm25_rank"] = rank

                score = result["bm25_score"]

                if (
                    item["bm25_score"] is None
                    or score > item["bm25_score"]
                ):
                    item["bm25_score"] = score

            item["rrf_score"] += 1 / (settings.rrf_k + rank)

    # Retrieve from each query using both retrieval methods.
    for query_type, retrieval_query in queries:

        dense_results = search_dense(
            retrieval_query,
            top_k=settings.top_k_dense,
        )

        bm25_results = search_bm25(
            retrieval_query,
            top_k=settings.top_k_bm25,
        )

        add_results(
            dense_results,
            retrieval_type="dense",
            query_type=query_type,
        )

        add_results(
            bm25_results,
            retrieval_type="bm25",
            query_type=query_type,
        )

    ranked_results = sorted(
        fused_results.values(),
        key=lambda result: result["rrf_score"],
        reverse=True,
    )

    return ranked_results[:candidate_k]
