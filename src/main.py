
import time

from fastapi import FastAPI, HTTPException

from src.pipeline import answer_question
from src.schemas import (
    QueryRequest,
    QueryResponse,
    Citation,
    ClaimVerification,
    HealthResponse,
)

app = FastAPI(
    title="ClauseGuard API",
    description="Enterprise Document QA using Hybrid RAG and NLI Verification",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="healthy",
        project="ClauseGuard",
    )


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    start_time = time.perf_counter()

    try:
        result = answer_question(request.question)

        citations = []
        for source in result.get("sources", []):
            metadata = source.get("metadata", source)

            citation = Citation(
                source_file=metadata.get("source_file", "Unknown"),
                page_number=metadata.get("page_number", 0),
                section_title=metadata.get("section_title", "Unknown"),
            )

            if citation not in citations:
                citations.append(citation)

        verification = result.get("verification", {})
        claims = []

        for item in verification.get("claims", []):
            supporting_citations = []

            if item.get("status") == "supported":
                evidence_file = item.get("best_evidence_file")
                evidence_page = item.get("best_evidence_page")

                if evidence_file and evidence_page is not None:
                    supporting_citations.append(
                        Citation(
                            source_file=evidence_file,
                            page_number=evidence_page,
                            section_title="Unknown",
                        )
                    )

            claims.append(
                ClaimVerification(
                    claim=item.get("claim", ""),
                    verdict=item.get("status", "unsupported"),
                    confidence=float(item.get("entailment_score", 0.0)),
                    supporting_citations=supporting_citations,
                )
            )

        return QueryResponse(
            question=request.question,
            answer=result.get("answer", ""),
            abstained=result.get("abstained", True),
            citations=citations,
            claims=claims,
            latency_seconds=round(
                time.perf_counter() - start_time, 3
            ),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(exc)}",
        )
