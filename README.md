\# ClauseGuard

\### Enterprise Document QA System using Hybrid RAG and NLI Verification



ClauseGuard is an AI-powered regulatory document question-answering system that retrieves relevant information from regulatory PDFs, generates context-grounded answers, and verifies individual claims to reduce hallucinations.



It combines \*\*Hybrid Retrieval-Augmented Generation (RAG)\*\*, \*\*Cross-Encoder Reranking\*\*, and \*\*Natural Language Inference (NLI)\*\* to provide evidence-based answers with document citations and a controlled abstention mechanism.



\## Key Features



\- \*\*PDF Ingestion:\*\* Extracts and processes regulatory documents.

\- \*\*Text Chunking:\*\* Splits documents into overlapping chunks while retaining metadata.

\- \*\*Semantic Search:\*\* Uses Sentence Transformers embeddings for dense retrieval.

\- \*\*Keyword Search:\*\* Uses BM25 for lexical retrieval.

\- \*\*Hybrid Retrieval:\*\* Combines dense and keyword results using Reciprocal Rank Fusion (RRF).

\- \*\*Cross-Encoder Reranking:\*\* Reorders retrieved chunks based on query relevance.

\- \*\*LLM Answer Generation:\*\* Uses Groq-hosted LLMs to generate answers from retrieved evidence.

\- \*\*Claim-Level Verification:\*\* Uses an NLI model to classify claims as supported, unsupported, or contradicted.

\- \*\*Abstention Mechanism:\*\* Avoids returning answers when evidence is insufficient or contradictory.

\- \*\*Source Citations:\*\* Provides document names and page references.

\- \*\*REST API:\*\* Exposes functionality through FastAPI.

\- \*\*Docker Support:\*\* Runs the application in a containerized environment.



\## Architecture



```text

&#x20;            Regulatory PDF Documents

&#x20;                      |

&#x20;                      v

&#x20;               PDF Extraction

&#x20;                      |

&#x20;                      v

&#x20;               Text Chunking

&#x20;                      |

&#x20;                      v

&#x20;             Embedding Generation

&#x20;                      |

&#x20;             +--------+--------+

&#x20;             |                 |

&#x20;             v                 v

&#x20;        Dense Retrieval    BM25 Retrieval

&#x20;             |                 |

&#x20;             +--------+--------+

&#x20;                      |

&#x20;                      v

&#x20;             Reciprocal Rank Fusion

&#x20;                      |

&#x20;                      v

&#x20;               Cross-Encoder

&#x20;                 Reranking

&#x20;                      |

&#x20;                      v

&#x20;              Relevant Context

&#x20;                      |

&#x20;                      v

&#x20;               Groq LLM

&#x20;              Answer Generation

&#x20;                      |

&#x20;                      v

&#x20;             Claim Extraction

&#x20;                      |

&#x20;                      v

&#x20;               NLI Verifier

&#x20;                      |

&#x20;                      v

&#x20;            Supported / Unsupported

&#x20;               / Contradicted

&#x20;                      |

&#x20;                      v

&#x20;             Final Answer or

&#x20;                Abstention

&#x20;                      |

&#x20;                      v

&#x20;                FastAPI

```



\## Technology Stack



| Component | Technology |

|---|---|

| Language | Python |

| LLM Integration | LangChain, Groq |

| Embeddings | Sentence Transformers |

| Vector Database | ChromaDB |

| Keyword Retrieval | BM25 |

| Hybrid Retrieval | Reciprocal Rank Fusion |

| Reranking | Cross-Encoder |

| Claim Verification | NLI, DeBERTa |

| API Framework | FastAPI |

| Validation | Pydantic |

| Testing | Pytest |

| Experiment Tracking | MLflow |

| Containerization | Docker |



\## Project Structure



```text

ClauseGuard/

|

|-- src/

|   |-- config.py

|   |-- ingest.py

|   |-- retriever.py

|   |-- bm25.py

|   |-- hybrid.py

|   |-- reranker.py

|   |-- generator.py

|   |-- verifier.py

|   |-- pipeline.py

|   |-- schemas.py

|   |-- main.py

|

|-- data/

|-- eval/

|-- tests/

|   |-- test\_api.py

|

|-- requirements.txt

|-- Dockerfile

|-- .dockerignore

|-- .env.example

|-- README.md

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd ClauseGuard

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows:



```cmd

.venv\\Scripts\\activate

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Configure environment variables



Create a `.env` file using `.env.example` as a template.



Add your Groq API key and the configuration values required by the application.



Never commit `.env` or expose API keys publicly.



\### 5. Run the application



```bash

uvicorn src.main:app --reload

```



API documentation:



\- Swagger UI: http://127.0.0.1:8000/docs

\- Health endpoint: http://127.0.0.1:8000/health



\## API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | `/health` | Checks API health |

| POST | `/query` | Queries regulatory documents |



\### Example Query



\*\*Request\*\*



```json

{

&#x20; "question": "What is a contra trade under SEBI regulations?"

}

```



\*\*Response structure\*\*



```json

{

&#x20; "question": "What is a contra trade under SEBI regulations?",

&#x20; "answer": "Generated answer based on retrieved evidence.",

&#x20; "abstained": false,

&#x20; "citations": \[],

&#x20; "claims": \[],

&#x20; "latency\_seconds": 2.5

}

```



The response contains the generated answer, abstention status, citations, claim verification results, and processing latency. The example values are illustrative.



\## Docker Setup



\### Build the image



```bash

docker build -t clauseguard:1.0 .

```



\### Run the container



```bash

docker run -d \\

&#x20; --name clauseguard-api \\

&#x20; --env-file .env \\

&#x20; -p 8000:8000 \\

&#x20; clauseguard:1.0

```



\### Check running containers



```bash

docker ps

```



\### View logs



```bash

docker logs clauseguard-api

```



\### Stop the container



```bash

docker stop clauseguard-api

```



\### Remove the container



```bash

docker rm clauseguard-api

```



\## Testing



Run automated API tests:



```bash

python -m pytest -v

```



Current test coverage includes:



\- Health endpoint validation.

\- Rejection of questions shorter than the allowed minimum.

\- Rejection of requests with missing questions.



\*\*Latest verified result: 3 tests passed.\*\*



\## Evaluation Results



The project was evaluated using a 40-question benchmark containing answerable and unanswerable questions.



| Metric | Result |

|---|---:|

| Total questions | 40 |

| Successful evaluations | 40 |

| Failed evaluations | 0 |

| Answerability accuracy | 72.50% |

| Answerable recall | 65.62% |

| Correct unanswerable rejection rate | 100% |

| Average keyword coverage | 40.62% |

| Source hit rate | 100% |

| Supported rate on answerable questions | 65.62% |



These are benchmark results, not a claim of production-level accuracy. Source hit rate measures document-level retrieval, not exact clause-level correctness.



\## Limitations and Future Improvements



\- Improve answer recall and reduce false abstentions.

\- Improve clause-level retrieval and keyword coverage.

\- Strengthen claim extraction and verification consistency.

\- Expand the evaluation dataset.

\- Add more comprehensive automated tests.

\- Improve observability and production deployment.

\- Add CI/CD integration and deployment monitoring.



\## Learning Outcomes



Through this project, I worked with:



\- Retrieval-Augmented Generation architecture.

\- Dense and sparse information retrieval.

\- Vector databases and semantic search.

\- Reciprocal Rank Fusion.

\- Cross-Encoder reranking.

\- LLM-based question answering.

\- Natural Language Inference for hallucination detection.

\- FastAPI development and Pydantic validation.

\- Docker containerization and automated testing.



\---



\*\*ClauseGuard — Making regulatory document QA more evidence-driven and reliable.\*\*
