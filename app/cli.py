import argparse
import json
import time
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.evaluation import (
    average,
    citation_metrics,
    load_jsonl,
    resolve_relevant,
    retrieval_metrics,
    similarity_scores,
)
from app.ingestion.loader import load_chunks
from app.services.embeddings import GoogleEmbeddingService
from app.services.rag import RAGService
from app.services.provisioning import provision_vector_search
from app.services.vector_store import VertexVectorStore


def ingest(data_dir: Path) -> None:
    settings = get_settings()
    chunks = load_chunks(data_dir)
    print(f"Loaded {len(chunks)} chunks; loading embedding checkpoint...")
    embedder = GoogleEmbeddingService(settings)
    cache_path = settings.embedding_cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, list[float]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue  # Ignore a final partial record after an interrupted write.
            if (
                item.get("model") == settings.embedding_model
                and item.get("dimension") == settings.embedding_dimension
                and len(item.get("vector", [])) == settings.embedding_dimension
            ):
                cached[item["id"]] = item["vector"]
    print(
        f"Resuming with {sum(chunk.id in cached for chunk in chunks)}/"
        f"{len(chunks)} cached embeddings. Limit: "
        f"{settings.embedding_requests_per_minute} requests/minute."
    )
    with cache_path.open("a", encoding="utf-8") as cache:
        for position, chunk in enumerate(chunks, start=1):
            if chunk.id not in cached:
                vector = embedder.embed_documents([chunk.text])[0]
                cached[chunk.id] = vector
                cache.write(
                    json.dumps(
                        {
                            "id": chunk.id,
                            "model": settings.embedding_model,
                            "dimension": settings.embedding_dimension,
                            "vector": vector,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                cache.flush()
            if position % 10 == 0 or position == len(chunks):
                print(f"Embedded/checkpointed {position}/{len(chunks)}")
    vectors = [cached[chunk.id] for chunk in chunks]
    print("Embedding complete; upserting vectors into Vertex AI Vector Search...")
    VertexVectorStore(settings).upsert(chunks, vectors)
    print(f"Upserted {len(chunks)} chunks and wrote {settings.metadata_manifest}")


def provision() -> None:
    resources = provision_vector_search(get_settings())
    print("\nProvisioning complete. Add these values to .env:\n")
    print(resources.env_block())
    print("\nResource details:")
    print(json.dumps(resources.as_dict(), indent=2))


def benchmark_retrieval() -> None:
    settings = get_settings()
    chunks = load_chunks(settings.data_dir)
    cases = load_jsonl(Path("evaluation/retrieval_eval.jsonl"))
    embedder = GoogleEmbeddingService(settings)
    matrix = np.asarray(embedder.embed_documents([chunk.text for chunk in chunks]), dtype=np.float32)
    for metric in ("cosine", "euclidean", "manhattan"):
        rows, latencies = [], []
        for case in cases:
            query = np.asarray(embedder.embed_query(case["question"]), dtype=np.float32)
            started = time.perf_counter()
            scores = similarity_scores(query, matrix, metric)
            order = np.argsort(-scores)
            latencies.append((time.perf_counter() - started) * 1000)
            relevant = resolve_relevant(chunks, case["relevant"])
            rows.append(retrieval_metrics([chunks[i].id for i in order], relevant, settings.top_k))
        print(json.dumps({"metric": metric, **average(rows), "latency_ms": sum(latencies)/len(latencies)}, indent=2))


def evaluate_retriever() -> None:
    settings = get_settings()
    service = RAGService(settings)
    chunks = load_chunks(settings.data_dir)
    rows = []
    details = []
    for case in load_jsonl(Path("evaluation/retrieval_eval.jsonl")):
        started = time.perf_counter()
        vector = service.embedder.embed_query(case["question"])
        found = service.store.search(vector, settings.top_k)
        latency_ms = (time.perf_counter() - started) * 1000
        relevant = resolve_relevant(chunks, case["relevant"])
        metrics = retrieval_metrics([item.id for item in found], relevant, settings.top_k)
        rows.append(metrics)
        details.append(
            {
                "question": case["question"],
                "expected": case["relevant"],
                "metrics": metrics,
                "latency_ms": round(latency_ms, 1),
                "retrieved": [
                    {
                        "rank": rank,
                        "act": item.act,
                        "section_number": item.section_number,
                        "section_title": item.section_title,
                        "relevant": item.id in relevant,
                        "raw_distance": item.distance,
                    }
                    for rank, item in enumerate(found, start=1)
                ],
            }
        )
    report = {
        "summary": average(rows),
        "case_count": len(details),
        "warning": (
            "This small starter set is a pipeline check, not a statistically "
            "reliable measure of legal retrieval quality."
        ),
        "cases": details,
    }
    report_path = Path("artifacts/retrieval_evaluation.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved detailed report to {report_path}")


def diagnose_retrieval(question: str, top_k: int | None) -> None:
    settings = get_settings()
    embedder = GoogleEmbeddingService(settings)
    store = VertexVectorStore(settings)
    started = time.perf_counter()
    found = store.search(embedder.embed_query(question), top_k or settings.top_k)
    report = {
        "question": question,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "retrieved": [
            {
                "rank": rank,
                "act": item.act,
                "section_number": item.section_number,
                "section_title": item.section_title,
                "raw_distance": item.distance,
                "text_preview": item.text[:300],
            }
            for rank, item in enumerate(found, start=1)
        ],
    }
    print(json.dumps(report, indent=2))


def evaluate_generator() -> None:
    service = RAGService(get_settings())
    rows = []
    for case in load_jsonl(Path("evaluation/generation_eval.jsonl")):
        response = service.answer(case["question"], [])
        metrics = citation_metrics(response.answer, len(response.sources))
        metrics["expected_fact_recall"] = (
            sum(fact.casefold() in response.answer.casefold() for fact in case["expected_facts"])
            / max(len(case["expected_facts"]), 1)
        )
        refusal_terms = ("insufficient", "not provided", "cannot determine", "qualified")
        refused = any(term in response.answer.casefold() for term in refusal_terms)
        metrics["refusal_correctness"] = float(refused == case["should_refuse"])
        metrics["latency_ms"] = response.retrieval_ms + response.generation_ms
        rows.append(metrics)
    print(json.dumps(average(rows), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="LegalHR operations")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("provision-vector-search")
    ingest_parser = commands.add_parser("ingest")
    ingest_parser.add_argument("--data-dir", type=Path, default=get_settings().data_dir)
    commands.add_parser("benchmark-retrieval")
    commands.add_parser("evaluate-retriever")
    commands.add_parser("evaluate-generator")
    diagnose_parser = commands.add_parser("diagnose-retrieval")
    diagnose_parser.add_argument("--question", required=True)
    diagnose_parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()
    if args.command == "provision-vector-search":
        provision()
    elif args.command == "ingest":
        ingest(args.data_dir)
    elif args.command == "benchmark-retrieval":
        benchmark_retrieval()
    elif args.command == "evaluate-retriever":
        evaluate_retriever()
    elif args.command == "diagnose-retrieval":
        diagnose_retrieval(args.question, args.top_k)
    else:
        evaluate_generator()


if __name__ == "__main__":
    main()