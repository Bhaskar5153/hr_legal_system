from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    google_cloud_project: str = ""
    google_cloud_location: str = "global"
    vector_location: str = "us-central1"
    google_genai_use_vertexai: bool = True
    generation_model: str = "gemini-2.5-pro"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = Field(default=768, ge=128, le=3072)
    embedding_requests_per_minute: int = Field(default=10, ge=1, le=600)
    embedding_max_retries: int = Field(default=8, ge=1, le=20)
    embedding_cache: Path = Path("artifacts/embedding_cache.jsonl")
    vector_index_id: str = ""
    vector_index_endpoint_id: str = ""
    vector_deployed_index_id: str = ""
    vector_distance: Literal["cosine", "euclidean", "dot_product"] = "cosine"
    top_k: int = Field(default=6, ge=1, le=20)
    max_context_chars: int = Field(default=24000, ge=2000)
    metadata_manifest: Path = Path("artifacts/manifest.jsonl")
    data_dir: Path = Path("data/indian_legal_law_data")
    vector_index_display_name: str = "legalHR-labour-law-index"
    vector_endpoint_display_name: str = "legelHR-labour-law-endpoint"
    vector_deployed_index_name: str = "legalhr_deployed"
    vector_machine_type: str = "e2-standard-2"
    vector_min_replicas: int = Field(default=1, ge=1)
    vector_max_replicas: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_vertex_config(self) -> "Settings":
        if self.vector_max_replicas < self.vector_min_replicas:
            raise ValueError("VECTOR_MAX_REPLICAS must be >= VECTOR_MIN_REPLICAS")
        return self

    def require_gcp(self, *, vector: bool = False) -> None:
        missing = []
        if not self.google_cloud_project:
            missing.append("GOOGLE_CLOUD_PROJECT")
        if vector:
            for env_name, value in (
                ("VECTOR_INDEX_ID", self.vector_index_id),
                ("VECTOR_INDEX_ENDPOINT_ID", self.vector_index_endpoint_id),
                ("VECTOR_DEPLOYED_INDEX_ID", self.vector_deployed_index_id),
            ):
                if not value:
                    missing.append(env_name)
        if missing:
            raise RuntimeError(f"Missing required configuration: {', '.join(missing)}")


@lru_cache
def get_settings() -> Settings:
    return Settings()