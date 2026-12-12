
import argparse
import json
from datetime import datetime
from pathlib import Path

from src.pipeline import answer_question


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "eval" / "eval_questions.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval"


def is_rate_limit_error(error: Exception | str) -> bool:
    """Identify provider quota/rate-limit errors that should stop a run."""

    message = str(error).lower()

    indicators = (
        "429",
        "rate_limit_exceeded",
        "rate limit reached",
        "tokens per day",
        "quota exceeded",
        "insufficient_quota",
    )

    return any(indicator in message for indicator in indicators)


def evaluate_question(item: dict) -> dict:
    """Run one question through ClauseGuard and calculate its metrics."""

    question = item["question"]
    expected_answerable = item["expected_answerable"]

    try:
        result = answer_question(question)

        predicted_answerable = not result["abstained"]
        answer = result["answer"]

        expected_keywords = item.get("expected_keywords", [])
        normalized_answer = answer.lower()

        matched_keywords = [
            keyword
            for keyword in expected_keywords
            if keyword.lower() in normalized_answer
        ]

        keyword_coverage = (
            len(matched_keywords) / len(expected_keywords)
            if expected_keywords
            else None
        )

        relevant_sources = item.get("relevant_sources", [])

        retrieved_sources = list({
            source["source_file"]
            for source in result.get("sources", [])
        })

        source_hit = (
            any(source in retrieved_sources for source in relevant_sources)
            if relevant_sources
            else None
        )

        verification_status = result["verification"]["overall_status"]

        return {
            "id": item["id"],
            "question": question,
            "expected_answerable": expected_answerable,
            "predicted_answerable": predicted_answerable,
            "answerability_correct": (
                expected_answerable == predicted_answerable
            ),
            "abstained": result["abstained"],
            "verification_status": verification_status,
            "keyword_coverage": keyword_coverage,
            "matched_keywords": matched_keywords,
            "source_hit": source_hit,
            "retrieved_sources": retrieved_sources,
            "answer": answer,
            "error": None,
        }

    except Exception as error:
        return {
            "id": item["id"],
            "question": question,
            "expected_answerable": expected_answerable,
            "predicted_answerable": None,
            "answerability_correct": None,
            "abstained": None,
            "verification_status": "error",
            "keyword_coverage": None,
            "matched_keywords": [],
            "source_hit": None,
            "retrieved_sources": [],
            "answer": None,
            "error": str(error),
        }


def calculate_metrics(results: list[dict]) -> dict:
    """Calculate aggregate metrics without mixing errors with predictions."""

    successful = [
        result for result in results
        if result.get("error") is None
        and result.get("predicted_answerable") is not None
    ]

    answerable_results = [
        result for result in successful
        if result["expected_answerable"] is True
    ]

    unanswerable_results = [
        result for result in successful
        if result["expected_answerable"] is False
    ]

    correct = sum(
        result["answerability_correct"]
        for result in successful
    )

    keyword_scores = [
        result["keyword_coverage"]
        for result in successful
        if result["keyword_coverage"] is not None
    ]

    source_scores = [
        result["source_hit"]
        for result in successful
        if result["source_hit"] is not None
    ]

    supported_answerable = sum(
        result["verification_status"] == "supported"
        for result in answerable_results
    )

    correctly_rejected = sum(
        result["predicted_answerable"] is False
        for result in unanswerable_results
    )

    return {
        "total_questions": len(results),
        "successful_questions": len(successful),
        "failed_questions": len(results) - len(successful),
        "answerability_accuracy": (
            round(correct / len(successful), 4)
            if successful else None
        ),
        "answerable_questions_evaluated": len(answerable_results),
        "answerable_recall": (
            round(
                sum(
                    result["predicted_answerable"] is True
                    for result in answerable_results
                ) / len(answerable_results),
                4,
            )
            if answerable_results else None
        ),
        "unanswerable_questions_evaluated": len(unanswerable_results),
        "correct_unanswerable_rejection_rate": (
            round(correctly_rejected / len(unanswerable_results), 4)
            if unanswerable_results else None
        ),
        "average_keyword_coverage": (
            round(sum(keyword_scores) / len(keyword_scores), 4)
            if keyword_scores else None
        ),
        "source_hit_rate": (
            round(sum(source_scores) / len(source_scores), 4)
            if source_scores else None
        ),
        "supported_rate_on_answerable_questions": (
            round(
                supported_answerable / len(answerable_results),
                4,
            )
            if answerable_results else None
        ),
    }


def save_results(
    output_path: Path,
    results: list[dict],
    run_status: str,
    total_questions: int,
) -> None:
    """Write a checkpoint or final result to the run-specific output file."""

    output = {
        "project": "ClauseGuard",
        "run_status": run_status,
        "completed_questions": sum(
            result.get("error") is None
            for result in results
        ),
        "total_questions_in_run": total_questions,
        "metrics": calculate_metrics(results),
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the ClauseGuard RAG pipeline."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N questions.",
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume successful questions from a previous run JSON file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path. Must not already exist.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer.")

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset["questions"]

    if args.limit is not None:
        questions = questions[:args.limit]

    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (
            DEFAULT_OUTPUT_DIR
            / f"evaluation_results_{timestamp}.json"
        )
    else:
        output_path = args.output
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path

    if output_path.exists():
        parser.error(
            f"Output file already exists: {output_path}. "
            "Choose a new output path."
        )

    completed_by_id = {}

    if args.resume is not None:
        resume_path = args.resume
        if not resume_path.is_absolute():
            resume_path = PROJECT_ROOT / resume_path

        if not resume_path.exists():
            parser.error(f"Resume file not found: {resume_path}")

        with open(resume_path, "r", encoding="utf-8") as file:
            previous_output = json.load(file)

        for result in previous_output.get("results", []):
            # Only reuse successful questions. Failed questions are retried.
            if result.get("error") is None:
                completed_by_id[result["id"]] = result

        print(
            f"Resuming from: {resume_path}\n"
            f"Previously completed questions found: "
            f"{len(completed_by_id)}"
        )

    results_by_id = dict(completed_by_id)

    print("\nStarting ClauseGuard evaluation")
    print(f"Questions in this run: {len(questions)}")
    print(f"Output file: {output_path}")
    print("-" * 55)

    run_status = "completed"
    processed_this_run = 0

    for index, item in enumerate(questions, start=1):
        question_id = item["id"]

        if question_id in completed_by_id:
            print(
                f"\n[{index}/{len(questions)}] "
                f"{question_id}: SKIPPED (already completed)"
            )
            continue

        print(
            f"\n[{index}/{len(questions)}] "
            f"{question_id}: {item['question']}"
        )

        result = evaluate_question(item)
        results_by_id[question_id] = result
        processed_this_run += 1

        if result["error"] is not None:
            print("Status: ERROR")
            print("Reason:", result["error"])

            if is_rate_limit_error(result["error"]):
                print(
                    "\nProvider rate limit detected. "
                    "Stopping evaluation to avoid repeated failed calls."
                )
                run_status = "interrupted_rate_limit"
                break
        else:
            print("Expected answerable:", result["expected_answerable"])
            print("Predicted answerable:", result["predicted_answerable"])
            print("Verification:", result["verification_status"])

        # Save a checkpoint after every question.
        ordered_results = [
            results_by_id[item["id"]]
            for item in questions
            if item["id"] in results_by_id
        ]

        save_results(
            output_path,
            ordered_results,
            run_status="in_progress",
            total_questions=len(questions),
        )

    ordered_results = [
        results_by_id[item["id"]]
        for item in questions
        if item["id"] in results_by_id
    ]

    if run_status == "completed" and len(ordered_results) < len(questions):
        run_status = "incomplete"

    save_results(
        output_path,
        ordered_results,
        run_status=run_status,
        total_questions=len(questions),
    )

    metrics = calculate_metrics(ordered_results)

    print("\n" + "=" * 55)
    print("EVALUATION SUMMARY")
    print("=" * 55)
    print("Run status:", run_status)
    print("Questions processed this run:", processed_this_run)

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
