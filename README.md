# ClauseGuard
### Evidence-Grounded Regulatory Document Intelligence using Hybrid RAG & Claim-Level Verification

**An AI-powered regulatory document question-answering system designed to retrieve, generate, and verify answers from complex regulatory PDFs while reducing unsupported AI-generated claims.**

LIVE API

[https://clauseguard.onrender.com/docs](https://clauseguard.onrender.com/docs**?utm_source=chatgpt.com)

---

## Overview

Regulatory documents contain dense legal language, lengthy clauses, cross-references, and precise compliance requirements. Extracting reliable answers from these documents using conventional keyword search or an unverified LLM can lead to incomplete retrieval, incorrect interpretations, and hallucinated information.

**ClauseGuard** addresses this problem through an end-to-end Retrieval-Augmented Generation (RAG) pipeline that combines semantic search, lexical retrieval, neural reranking, LLM-based answer generation, and Natural Language Inference (NLI) verification.

Unlike a conventional document chatbot, ClauseGuard evaluates generated answers at the individual claim level, checks them against retrieved evidence, and can abstain when the available evidence is insufficient or contradictory.

The system exposes its functionality through a FastAPI REST API and returns structured answers, verification results, source citations, and processing latency.

## Key Engineering Highlights

- **Hybrid Information Retrieval:** Combines dense vector search and BM25 lexical retrieval to capture both semantic relevance and exact regulatory terminology.
- **Reciprocal Rank Fusion (RRF):** Merges independently retrieved results into a unified candidate ranking.
- **Neural Reranking:** Uses a Cross-Encoder to improve the relevance of retrieved evidence before generation.
- **Grounded Answer Generation:** Uses a Groq-hosted LLM through LangChain to generate answers from retrieved regulatory context.
- **Claim-Level Verification:** Applies a DeBERTa-based NLI model to classify generated claims as supported, unsupported, or contradicted.
- **Controlled Abstention:** Prevents the system from treating unsupported or contradictory evidence as a reliable answer.
- **Evidence Traceability:** Returns document-level and page-level source citations.
- **Evaluation-Driven Development:** Uses a 40-question benchmark containing both answerable and unanswerable questions to assess system behavior.
- **API Integration:** Exposes document question answering through FastAPI with Pydantic request and response validation.

## System Architecture

```mermaid
flowchart TD
    A[Regulatory PDF Documents] --> B[PDF Extraction]
    B --> C[Text Chunking and Metadata]
    C --> D[Embedding Generation]
    D --> E[Dense Vector Retrieval]
    C --> F[BM25 Indexing]
    F --> G[Keyword Retrieval]
    E --> H[Reciprocal Rank Fusion]
    G --> H
    H --> I[Cross-Encoder Reranking]
    I --> J[Relevant Evidence Context]
    J --> K[Groq LLM]
    K --> L[Generated Answer]
    L --> M[Claim Extraction]
    M --> N[NLI Verification]
    J --> N
    N --> O{Evidence Assessment}
    O -->|Supported| P[Verified Answer with Citations]
    O -->|Unsupported or Contradicted| Q[Controlled Abstention]
    P --> R[FastAPI Response]
    Q --> R
```

## How the System Works

### 1. Document Ingestion and Processing

- Loads regulatory PDF documents.
- Extracts document text and prepares it for retrieval.
- Splits content into overlapping chunks to preserve relevant context.
- Retains metadata such as source document, page number, and chunk identifiers.
- Generates semantic embeddings for dense retrieval.
- Builds a BM25 index for lexical search.
- Stores vector representations in ChromaDB.

### 2. Hybrid Retrieval

A single retrieval method may fail to capture both conceptual meaning and exact regulatory terminology.

ClauseGuard combines:

- **Dense Retrieval:** Sentence Transformer embeddings capture semantic similarity.
- **Sparse Retrieval:** BM25 identifies exact terms, phrases, and regulatory references.
- **Reciprocal Rank Fusion:** Combines the rankings without depending on directly comparable raw retrieval scores.

This produces a unified candidate set for the next retrieval stage.

### 3. Cross-Encoder Reranking

The retrieved candidates are passed through a Cross-Encoder reranker.

Instead of relying only on embedding similarity, the model evaluates the relationship between the query and each candidate passage to improve evidence relevance.

The highest-ranked passages are passed to the answer-generation stage.

### 4. LLM-Based Answer Generation

The retrieved evidence is supplied to a Groq-hosted language model through LangChain.

The generation stage is designed to:

- Answer using the retrieved regulatory context.
- Avoid unsupported factual additions.
- Preserve relevant regulatory conditions and exceptions.
- Produce focused answers rather than unrelated explanations.

### 5. Claim-Level NLI Verification

Generated answers are decomposed into individual claims.

Each claim is evaluated against retrieved evidence using a DeBERTa-based Natural Language Inference model.

The verifier classifies claims into three categories:

| Verdict | Meaning |
|---|---|
| Supported | Retrieved evidence supports the claim. |
| Unsupported | Available evidence does not sufficiently establish the claim. |
| Contradicted | Retrieved evidence conflicts with the claim. |

This additional verification stage helps identify unsupported statements that may otherwise appear convincing.

### 6. Controlled Abstention and Citations

The system evaluates the verification results before returning an answer.

When evidence is insufficient or contradictory, ClauseGuard can abstain rather than present an unreliable answer as established fact.

The API response includes:

- Generated answer
- Abstention status
- Source document references
- Page-level citations
- Individual claim verdicts
- Verification confidence scores
- Processing latency

## Dataset and Processing Scope

The current implementation uses two regulatory PDF documents:

| Document | Source file |
|---|---|
| SEBI Prohibition of Insider Trading Regulations, 2015 (amended March 2025) | `RBI_Cards_2025.pdf` |
| RBI Master Direction – Know Your Customer (KYC), updated August 2025 | `RBI_KYC_2025.pdf` |

**Current processing statistics:**

| Parameter | Value |
|---|---:|
| Regulatory documents | 2 |
| Total document pages | 189 |
| Processed chunks | 525 |
| Chunk size | 1,000 characters |
| Chunk overlap | 150 characters |

These figures describe the current processed dataset and configuration.

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming Language | Python |
| LLM Integration | LangChain, Groq |
| Language Model | `openai/gpt-oss-120b` |
| Embeddings | Sentence Transformers |
| Embedding Model | `all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| Lexical Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Reranker Model | `ms-marco-MiniLM-L-6-v2` |
| Claim Verification | Natural Language Inference, DeBERTa |
| API Framework | FastAPI |
| Data Validation | Pydantic |
| Testing | Pytest |
| Containerization | Docker |

## Evaluation and Benchmark Results

ClauseGuard was evaluated using a **40-question benchmark** containing answerable and unanswerable regulatory questions.

The evaluation measures answerability decisions, retrieval behavior, answer coverage, and the system's ability to reject questions that cannot be answered from the available documents.

### Latest Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| Total benchmark questions | 40 |
| Successful evaluations | 40 |
| Failed evaluations | 0 |
| Answerability accuracy | 72.50% |
| Answerable recall | 65.62% |
| Correct unanswerable rejection rate | 100% |
| Average keyword coverage | 40.62% |
| Document-level source hit rate | 100% |
| Supported rate on answerable questions | 65.62% |

### What These Results Tell Us

- The system correctly rejected all eight questions designated as unanswerable in the benchmark.
- It achieved a 100% document-level source hit rate, meaning the expected source document appeared in retrieval results for the evaluated questions.
- Answerable recall of 65.62% highlights an opportunity to reduce false abstentions.
- Keyword coverage of 40.62% indicates that retrieval and answer completeness still require improvement.

**Important:** Document-level source hit rate does not establish exact clause-level correctness. These results represent the current benchmark, not production-level accuracy or a guarantee against hallucinations.

## Engineering Challenges and Improvements

Building a reliable regulatory RAG system required addressing problems beyond simply connecting an LLM to a vector database.

| Challenge | Engineering approach |
|---|---|
| Semantic retrieval missing exact regulatory terminology | Combined dense retrieval with BM25 |
| Different retrieval methods producing different rankings | Implemented Reciprocal Rank Fusion |
| Relevant evidence appearing lower in candidate results | Added Cross-Encoder reranking |
| Generated answers containing unsupported statements | Introduced claim-level NLI verification |
| Contradictory or insufficient evidence | Implemented controlled abstention |
| PDF extraction producing noisy or fused text | Investigated evidence segmentation and text normalization |
| Answerable questions being rejected | Used benchmark evaluation and targeted retrieval/verifier diagnostics |

The evaluation process also revealed that improving retrieval relevance alone does not guarantee answer correctness. Generation quality, evidence segmentation, claim extraction, and verification consistency all influence the final result.

## Project Structure

```text
ClauseGuard/
│
├── data/
│   └── raw/
│       ├── RBI_Cards_2025.pdf
│       └── RBI_KYC_2025.pdf
│
├── eval/
│   ├── eval_questions.json
│   ├── evaluate_retrieval.py
│   ├── final_evaluation.json
│   └── run_evaluation.py
│
├── src/
│   ├── config.py
│   ├── ingest.py
│   ├── retriever.py
│   ├── bm25.py
│   ├── hybrid.py
│   ├── reranker.py
│   ├── generator.py
│   ├── verifier.py
│   ├── pipeline.py
│   ├── regulatory_context.py
│   ├── schemas.py
│   └── main.py
│
├── tests/
│   └── test_api.py
│
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SrustiVM/ClauseGuard.git
cd ClauseGuard
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```cmd
.venv\Scripts\activate
```

Activate on Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file using the example configuration:

```bash
copy .env.example .env
```

Add your own Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Keep your API key private. Never commit the `.env` file.

### 5. Prepare the Document Index

Run the project's document ingestion process to extract, chunk, embed, and index the regulatory PDFs.

Use the ingestion entry point and configuration defined in `src/ingest.py`.

### 6. Start the FastAPI Application

```bash
uvicorn src.main:app --reload
```

The API will be available at:

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

## API Usage

### Health Check

```http
GET /health
```

### Query Regulatory Documents

```http
POST /query
Content-Type: application/json
```

**Request:**

```json
{
  "question": "What is a contra trade under SEBI regulations?"
}
```

**Illustrative response structure:**

```json
{
  "question": "What is a contra trade under SEBI regulations?",
  "answer": "Answer generated from retrieved regulatory evidence.",
  "abstained": false,
  "citations": [
    {
      "source_file": "RBI_Cards_2025.pdf",
      "page_number": 71,
      "section_title": "Relevant regulatory section"
    }
  ],
  "claims": [
    {
      "claim": "Illustrative regulatory claim",
      "verdict": "supported",
      "confidence": 0.98,
      "supporting_citations": []
    }
  ],
  "latency_seconds": 2.5
}
```

Response values above are illustrative and do not represent a captured live API response.

## Docker Support

A Dockerfile is included for containerizing the FastAPI application.

Build:

```bash
docker build -t clauseguard:1.0 .
```

Run:

```bash
docker run -d --name clauseguard-api --env-file .env -p 8000:8000 clauseguard:1.0
```

Check container status:

```bash
docker ps
```

View logs:

```bash
docker logs clauseguard-api
```

Stop:

```bash
docker stop clauseguard-api
```

Remove:

```bash
docker rm clauseguard-api
```

The document index and generated vector database must be prepared and made available to the container according to the application's configured storage paths.

## Automated Testing

Run the API tests:

```bash
python -m pytest -v
```

Current automated test coverage includes:

- Health endpoint validation.
- Request validation for questions shorter than the minimum length.
- Request validation for missing question fields.

**Latest verified result: 3 tests passed.**

The automated API tests do not represent complete end-to-end RAG or model evaluation coverage.

## Limitations and Future Improvements

ClauseGuard is an actively developed engineering project. Current improvement areas include:

- Improving answerable-question recall and reducing false abstentions.
- Increasing clause-level retrieval precision and keyword coverage.
- Improving PDF extraction and evidence segmentation.
- Strengthening claim decomposition and verification consistency.
- Expanding the regulatory document collection and benchmark dataset.
- Adding more end-to-end and model-independent automated tests.
- Improving API observability, performance, and deployment reliability.
- Exploring CI/CD and experiment-tracking integration.

## Key Technical Learnings

Developing ClauseGuard provided practical experience with:

- Designing an end-to-end Retrieval-Augmented Generation architecture.
- Combining semantic and lexical information retrieval.
- Implementing Reciprocal Rank Fusion.
- Applying Cross-Encoder reranking to retrieval pipelines.
- Integrating LLMs through LangChain and Groq.
- Using Natural Language Inference for claim-level evidence verification.
- Designing abstention behavior for evidence-grounded AI systems.
- Processing regulatory PDFs and preserving source metadata.
- Building REST APIs with FastAPI and Pydantic.
- Evaluating retrieval and answerability using benchmark datasets.
- Debugging failures across retrieval, generation, and verification stages.

---

## About the Project

**ClauseGuard — Evidence-driven intelligence for regulatory documents.**

Built as an AI engineering project focused on improving the reliability, traceability, and evaluation of LLM-powered document question answering.

**Repository:** https://github.com/SrustiVM/ClauseGuard

