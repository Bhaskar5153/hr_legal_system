import json
from pathlib import Path

from google.cloud import aiplatform
from google.cloud.aiplatform_v1.types import IndexDatapoint

from app.config import Settings
from app.models import Chunk, RetrievedChunk


class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self._items: dict[str, Chunk] | None = None

    def write(self, chunks: list[Chunk]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as stream:
            for chunk in chunks:
                stream.write(chunk.model_dump_json() + "\n")
        self._items = {chunk.id: chunk for chunk in chunks}

    def get(self, chunk_id: str) -> Chunk | None:
        if self._items is None:
            if not self.path.exists():
                raise RuntimeError(
                    f"Metadata manifest not found at {self.path}. Run ingestion first."
                )
            self._items = {
                item.id: item
                for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip() and (item := Chunk.model_validate_json(line))
            }
        return self._items.get(chunk_id)


class VertexVectorStore:
    def __init__(self, settings: Settings):
        settings.require_gcp(vector=True)
        self.settings = settings
        aiplatform.init(
            project=settings.google_cloud_project,
            location=settings.vector_location,
        )
        self.index = aiplatform.MatchingEngineIndex(
            settings.vector_index_id,
            project=settings.google_cloud_project,
            location=settings.vector_location,
        )
        self.endpoint = aiplatform.MatchingEngineIndexEndpoint(
            settings.vector_index_endpoint_id,
            project=settings.google_cloud_project,
            location=settings.vector_location,
        )
        self.manifest = Manifest(settings.metadata_manifest)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch_size: int = 100) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors must have equal lengths")
        self.manifest.write(chunks)
        datapoints = [
            IndexDatapoint(datapoint_id=chunk.id, feature_vector=vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(datapoints), batch_size):
            self.index.upsert_datapoints(datapoints=datapoints[start : start + batch_size])

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        neighbors = self.endpoint.find_neighbors(
            deployed_index_id=self.settings.vector_deployed_index_id,
            queries=[query_vector],
            # Fetch extra candidates because some source files contain duplicate
            # excerpts under different filenames or Act labels.
            num_neighbors=min(top_k * 3, 100),
            return_full_datapoint=False,
        )
        results: list[RetrievedChunk] = []
        seen_text: set[str] = set()
        for neighbor in neighbors[0]:
            chunk = self.manifest.get(str(neighbor.id))
            if chunk:
                normalized_text = " ".join(chunk.text.casefold().split())
                if normalized_text in seen_text:
                    continue
                seen_text.add(normalized_text)
                distance = float(neighbor.distance)
                # Vertex returns a distance-like value; expose a monotonic display score.
                score = 1.0 / (1.0 + max(distance, 0.0))
                results.append(
                    RetrievedChunk(**chunk.model_dump(), score=score, distance=distance)
                )
                if len(results) == top_k:
                    break
        return results