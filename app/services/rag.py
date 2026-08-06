import re
import time

from app.config import Settings
from app.models import ChatResponse, Source
from app.services.embeddings import GoogleEmbeddingService
from app.services.generator import GeminiGenerator
from app.services.vector_store import VertexVectorStore


DISCLAIMER = (
    "General legal information only—not legal advice. Verify current central and "
    "state law with a qualified Indian labour-law professional."
)


class RAGService:
    def __init__(
        self,
        settings: Settings,
        embedder: GoogleEmbeddingService | None = None,
        store: VertexVectorStore | None = None,
        generator: GeminiGenerator | None = None,
    ):
        self.settings = settings
        self.embedder = embedder or GoogleEmbeddingService(settings)
        self.store = store or VertexVectorStore(settings)
        self.generator = generator or GeminiGenerator(settings)

    def answer(self, question: str, history: list[dict], top_k: int | None = None) -> ChatResponse:
        started = time.perf_counter()
        query_vector = self.embedder.embed_query(question)
        chunks = self.store.search(query_vector, top_k or self.settings.top_k)
        retrieval_ms = (time.perf_counter() - started) * 1000

        generation_started = time.perf_counter()
        answer = self.generator.generate(question, chunks, history)
        generation_ms = (time.perf_counter() - generation_started) * 1000
        cited_labels = {int(value) for value in re.findall(r"\[S(\d+)\]", answer)}
        sources = [
            Source(
                label=f"S{i}",
                act=chunk.act,
                section_number=chunk.section_number,
                section_title=chunk.section_title,
                source_file=chunk.source_file,
                score=round(chunk.score, 4),
            )
            for i, chunk in enumerate(chunks, start=1)
            if not cited_labels or i in cited_labels
        ]
        return ChatResponse(
            answer=answer,
            sources=sources,
            retrieval_ms=round(retrieval_ms, 1),
            generation_ms=round(generation_ms, 1),
            disclaimer=DISCLAIMER,
        )