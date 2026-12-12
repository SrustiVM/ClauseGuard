
import argparse
import json
from datetime import datetime
from pathlib import Path

from src.reranker import rerank_results


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "eval" / "eval_questions.json"
OUTPUT_DIR = PROJECT_ROOT / "eval"


def evaluate_question(item: dict, top_k: int, candidate_k: int) -> dict:
    """Evaluate local retrieval and reranking for one question."""

    question = item["question"]
    expected_sources = item.get("relevant_sources", [])
    expected_keywords = item.get("expected_keywords", [])

    chunks = rerank_results(
        question,
        top_k=top_k,
        candidate_k=candidate_k,
    )

    retrieved_chunks = []

    for rank, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        source_file = metadata.get(
            "source_file",
            chunk.get("source_file"),
        )

        retrieved_chunks.append({
            "rank": rank,
            "chunk_id": chunk.get("chunk_id"),
            "source_file": source_file,
            "page_number": metadata.get("page_number"),
            "section_title": metadata.get("section_title"),
            "reranker_score": chunk.get("reranker_score"),
            "hybrid_rank": chunk.get("hybrid_rank"),
            "text": chunk.get("text", ""),
        })

    def source_hit_at(k: int):
        if not expected_sources:
            return None

        top_sources = {
            chunk["source_file"]
            for chunk in retrieved_chunks[:k]
            if chunk["source_file"] is not None
        }

        return any(
            source in top_sources
            for source in expected_sources
        )

    first_relevant_rank = None

    for chunk in retrieved_chunks:
        if chunk["source_file"] in expected_sources:
            first_relevant_rank = chunk["rank"]
            break

    reciprocal_rank = (
        1 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    ) if expected_sources else None

    combined_text = "\n".join(
        chunk["text"] for chunk in retrieved_chunks
    ).casefold()

    matched_keywords = [
        keyword
        for keyword in expected_keywords
        if keyword.casefold() in combined_text
    ]

    keyword_coverage = (
        len(matched_keywords) / len(expected_keywords)
        if expected_keywords
        else None
    )

    return {
        "id": item["id"],
        "question": question,
        "expected_answerable": item["expected_answerable"],
        "expected_sources": expected_sources,
        "retrieved_chunks": retrieved_chunks,
        "source_hit_at_3": source_hit_at(3),
        "source_hit_at_5": source_hit_at(5),
        "first_relevant_source_rank": first_relevant_rank,
        "reciprocal_rank": reciprocal_rank,
        "matched_keywords": matched_keywords,
        "keyword_coverage_in_retrieved_chunks": keyword_coverage,
        "error": None,
    }


def calculate_metrics(results: list[dict]) -> dict:
    """Calculate retrieval metrics from completed questions."""

    successful = [
        result for result in results
        if result["error"] is None
    ]

    source_labeled = [
        result for result in successful
        if result["expected_sources"]
    ]

    keyword_labeled = [
        result for result in successful
        if result["keyword_coverage_in_retrieved_chunks"] is not None
    ]

    def hit_rate(field: str):
        if not source_labeled:
            return None

        hits = sum(
            result[field] is True
            for result in source_labeled
        )

        return round(hits / len(source_labeled), 4)

    reciprocal_ranks = [
        result["reciprocal_rank"]
        for result in source_labeled
    ]

    keyword_scores = [
        result["keyword_coverage_in_retrieved_chunks"]
        for result in keyword_labeled
    ]

    return {
        "total_questions": len(results),
        "successful_questions": len(successful),
        "failed_questions": len(results) - len(successful),
        "questions_with_source_labels": len(source_labeled),
        "source_hit_rate_at_3": hit_rate("source_hit_at_3"),
        "source_hit_rate_at_5": hit_rate("source_hit_at_5"),
        "mean_reciprocal_rank": (
            round(
                sum(reciprocal_ranks) / len(reciprocal_ranks),
                4,
            )
            if reciprocal_ranks else None
        ),
        "average_keyword_coverage_in_retrieved_chunks": (
            round(
                sum(keyword_scores) / len(keyword_scores),
                4,
            )
            if keyword_scores else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ClauseGuard retrieval without LLM calls."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N questions.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of final reranked chunks to retrieve.",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Number of hybrid retrieval candidates before reranking.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer.")

    if args.top_k <= 0 or args.candidate_k <= 0:
        parser.error("--top-k and --candidate-k must be positive.")

    if args.top_k > args.candidate_k:
        parser.error("--top-k cannot exceed --candidate-k.")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    if args.limit is not None:
        questions = questions[:args.limit]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = (
        OUTPUT_DIR / f"retrieval_evaluation_{timestamp}.json"
    )

    print("\nStarting ClauseGuard offline retrieval evaluation")
    print(f"Questions: {len(questions)}")
    print(f"Hybrid candidates: {args.candidate_k}")
    print(f"Final reranked chunks: {args.top_k}")
    print(f"Output: {output_path}")
    print("-" * 60)

    results = []

    for index, item in enumerate(questions, start=1):
        print(
            f"\n[{index}/{len(questions)}] "
            f"{item['id']}: {item['question']}"
        )

        try:
            result = evaluate_question(
                item,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
            )

            print("Top-3 source hit:", result["source_hit_at_3"])
            print("Top-5 source hit:", result["source_hit_at_5"])
            print(
                "First relevant source rank:",
                result["first_relevant_source_rank"],
            )

        except Exception as error:
            result = {
                "id": item["id"],
                "question": item["question"],
                "expected_answerable": item["expected_answerable"],
                "expected_sources": item.get("relevant_sources", []),
                "retrieved_chunks": [],
                "source_hit_at_3": None,
                "source_hit_at_5": None,
                "first_relevant_source_rank": None,
                "reciprocal_rank": None,
                "matched_keywords": [],
                "keyword_coverage_in_retrieved_chunks": None,
                "error": str(error),
            }

            print("RETRIEVAL ERROR:", error)

        results.append(result)

        # Save after every question so completed results are preserved.
        output = {
            "project": "ClauseGuard",
            "evaluation_type": "offline_retrieval",
            "candidate_k": args.candidate_k,
            "top_k": args.top_k,
            "metrics": calculate_metrics(results),
            "results": results,
        }

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(output, file, indent=4, ensure_ascii=False)

    metrics = calculate_metrics(results)

    print("\n" + "=" * 60)
    print("OFFLINE RETRIEVAL EVALUATION SUMMARY")
    print("=" * 60)

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
