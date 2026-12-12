
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# Root directory of the ClauseGuard project
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration for the ClauseGuard application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    project_name: str = "ClauseGuard"
    environment: str = "development"

    # LLM
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Models
    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    reranker_model: str = (
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    nli_model: str = (
        "cross-encoder/nli-deberta-v3-small"
    )

    # Retrieval
    top_k_dense: int = 10
    top_k_bm25: int = 10
    top_k_rerank: int = 5
    rrf_k: int = 60

    # Vector database
    chroma_collection: str = "clauseguard_documents"

    # Directories
    data_dir: Path = BASE_DIR / "data"
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    eval_dir: Path = BASE_DIR / "eval"

    def create_directories(self) -> None:
        """Create required project data directories."""
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
