import random
import time

from google import genai
from google.genai import types
from google.genai.errors import ClientError

from app.config import Settings


class GoogleEmbeddingService:
    def __init__(self, settings: Settings):
        settings.require_gcp()
        self.settings = settings
        self.client = genai.Client(
            vertexai=True,
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
            http_options=types.HttpOptions(api_version="v1"),
        )
        self._last_request_started = 0.0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # gemini-embedding-001 currently accepts one text per request.
        return [self._embed(text, "RETRIEVAL_DOCUMENT") for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text, "RETRIEVAL_QUERY")

    def _embed(self, text: str, task_type: str) -> list[float]:
        minimum_interval = 60.0 / self.settings.embedding_requests_per_minute
        for attempt in range(self.settings.embedding_max_retries):
            elapsed = time.monotonic() - self._last_request_started
            if elapsed < minimum_interval:
                time.sleep(minimum_interval - elapsed)
            self._last_request_started = time.monotonic()
            try:
                response = self.client.models.embed_content(
                    model=self.settings.embedding_model,
                    contents=text,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.settings.embedding_dimension,
                        auto_truncate=True,
                    ),
                )
                if not response.embeddings:
                    raise RuntimeError("Vertex AI returned no embedding")
                return list(response.embeddings[0].values)
            except ClientError as exc:
                status = getattr(exc, "code", getattr(exc, "status_code", None))
                is_quota_error = status == 429 or "429" in str(exc)
                if not is_quota_error or attempt + 1 >= self.settings.embedding_max_retries:
                    raise
                delay = min(120.0, 10.0 * (2**attempt)) + random.uniform(0, 3)
                print(
                    f"Vertex embedding quota reached; retrying in {delay:.1f}s "
                    f"({attempt + 1}/{self.settings.embedding_max_retries})..."
                )
                time.sleep(delay)
        raise RuntimeError("Embedding retry loop ended unexpectedly")