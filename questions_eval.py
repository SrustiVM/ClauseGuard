
from src.reranker import rerank_results
from src.generator import generate_answer
from src.verifier import verify_answer

questions = [
    "What is a trading plan under the SEBI Insider Trading Regulations?",
    "What is the purpose of the RBI Master Direction on KYC?",
]

for question in questions:
    print("\n" + "=" * 100)
    print("QUESTION:", question)

    chunks = rerank_results(
        question,
        top_k=5,
        candidate_k=20,
    )

    print("\nRETRIEVED EVIDENCE:")

    for i, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]
        print(f"\nSOURCE {i}")
        print("FILE:", metadata["source_file"])
        print("PAGE:", metadata["page_number"])
        print("TEXT:\n", chunk["text"])

    generated = generate_answer(question, chunks)
    verification = verify_answer(generated["answer"], chunks)

    print("\nGENERATED ANSWER:\n", generated["answer"])
    print("\nVERIFICATION:", verification["overall_status"])

    for claim in verification["claims"]:
        print("\nCLAIM:", claim["claim"])
        print("STATUS:", claim["status"])
        print("ENTAILMENT:", claim["entailment_score"])
        print("CONTRADICTION:", claim["contradiction_score"])
