
from typing import Literal

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Metadata associated with an ingested document chunk."""

    source_file: str
    page_number: int
    section_title: str = "Unknown"
    chunk_id: str


class DocumentChunk(BaseModel):
    """A document chunk and its metadata."""

    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    """A retrieved chunk with retrieval and ranking scores."""

    text: str
    metadata: ChunkMetadata

    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    reranker_score: float | None = None


class Citation(BaseModel):
    """A citation pointing to a source document."""

    source_file: str
    page_number: int
    section_title: str


class ClaimVerification(BaseModel):
    """Verification result for an individual answer claim."""

    claim: str
    verdict: Literal[
        "supported",
        "unsupported",
        "contradicted",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_citations: list[Citation] = Field(
        default_factory=list
    )


class QueryRequest(BaseModel):
    """Incoming question from an API user."""

    question: str = Field(min_length=3, max_length=2000)


class QueryResponse(BaseModel):
    """Structured response returned by ClauseGuard."""

    question: str
    answer: str
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)
    claims: list[ClaimVerification] = Field(
        default_factory=list
    )
    latency_seconds: float | None = None


class IngestRequest(BaseModel):
    """Request to ingest a document."""

    filename: str = Field(min_length=1)


class IngestResponse(BaseModel):
    """Result of a document ingestion operation."""

    filename: str
    chunks_created: int
    status: Literal["success", "failed"]


class HealthResponse(BaseModel):
    """Application health status."""

    status: Literal["healthy", "unhealthy"]
    project: str
