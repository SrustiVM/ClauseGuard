
from src.config import settings
from src.reranker import rerank_results
from src.generator import (
    generate_answer,
    expand_retrieval_query,
    correct_unsupported_answer,
)
from src.verifier import verify_answer


def build_chunk_diagnostics(chunks):
    """Keep retrieved evidence and ranking information for debugging."""

    diagnostics = []

    for chunk in chunks:
        metadata = chunk.get("metadata", {})

        diagnostics.append({
            "chunk_id": chunk.get("chunk_id"),
            "source_file": metadata.get("source_file"),
            "page_number": metadata.get("page_number"),
            "section_title": metadata.get("section_title"),
            "text": chunk.get("text", ""),
            "hybrid_rank": chunk.get("hybrid_rank"),
            "reranker_rank": chunk.get("reranker_rank"),
            "reranker_score": chunk.get("reranker_score"),
            "rrf_score": chunk.get("rrf_score"),
        })

    return diagnostics


def answer_question(question: str) -> dict:
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    retrieval_query = expand_retrieval_query(question)

    print(f"\nOriginal query: {question}")
    print(f"Expanded query: {retrieval_query}")

    retrieved_chunks = rerank_results(
        question,
        top_k=settings.top_k_rerank,
        candidate_k=20,
        retrieval_query=retrieval_query,
    )

    generated = generate_answer(
        question,
        retrieved_chunks=retrieved_chunks,
    )

    original_answer = generated["answer"]

    initial_verification = verify_answer(
        original_answer,
        retrieved_chunks,
    )

    correction_attempted = False
    corrected_answer = None
    corrected_verification = None
    correction_error = None

    if initial_verification["should_abstain"]:
        correction_attempted = True

        print("\nInitial verification failed.")
        print("Attempting one evidence-guided correction...")

        try:
            corrected_answer = correct_unsupported_answer(
                question=question,
                original_answer=original_answer,
                verification=initial_verification,
                retrieved_chunks=retrieved_chunks,
            )

            corrected_verification = verify_answer(
                corrected_answer,
                retrieved_chunks,
            )

        except Exception as exc:
            correction_error = type(exc).__name__

            print(
                "\nCorrection failed. Returning a safe abstention. "
                f"Error type: {correction_error}"
            )

        if (
            corrected_verification is not None
            and not corrected_verification["should_abstain"]
        ):
            final_answer = corrected_answer
            verification = corrected_verification
        else:
            final_answer = (
                "I cannot provide a sufficiently verified answer from "
                "the available regulatory document evidence. "
                "Please review the retrieved sources."
            )

            # Preserve the actual initial verification if correction
            # could not be completed. Otherwise use its failed result.
            verification = (
                corrected_verification
                if corrected_verification is not None
                else initial_verification
            )

    else:
        final_answer = original_answer
        verification = initial_verification

    return {
        "question": question,
        "answer": final_answer,
        "sources": generated["sources"],
        "verification": verification,
        "abstained": verification["should_abstain"],
        "correction_attempted": correction_attempted,

        "diagnostics": {
            "expanded_query": retrieval_query,
            "original_answer": original_answer,
            "initial_verification": initial_verification,
            "corrected_answer": corrected_answer,
            "corrected_verification": corrected_verification,
            "correction_error": correction_error,
            "retrieved_chunks": build_chunk_diagnostics(
                retrieved_chunks
            ),
        },
    }
