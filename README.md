# hr_legal_system

An end-to-end, citation-first RAG application using:

Vertex AI through the Google Gen AI SDK
gemini-embedding-001 Google text embeddings
Vertex AI Vector Search as the production vector database
gemini-2.5-pro as the answer generator
FastAPI and a vanilla HTML/CSS/JavaScript interface
Offline retriever and generator evaluation
This is an information assistant, not a substitute for advice from a qualified Indian labour-law professional. The bundled laws may not contain the latest amendments or state-specific rules.

Architecture
JSON laws → normalize/chunk → Google embeddings → Vertex Vector Search → top-k evidence → Gemini 2.5 Pro → cited answer

Each answer carries [S1]-style citations that map back to an Act and section. The model is instructed not to answer beyond retrieved evidence.

Prerequisites
Python 3.11+
A Google Cloud project with billing enabled
Application Default Credentials:
**gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com**
Permission to create and deploy Vertex AI Vector Search resources. The included provisioning command creates them after you choose a metric.
Setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
Edit .env with your project and deployed index identifiers. Never commit it.

Compare similarity metrics
The benchmark uses labelled questions from evaluation/retrieval_eval.jsonl. Add representative HR questions and relevant section IDs for meaningful results.

**python -m app.cli benchmark-retrieval**
It reports Recall@K, MRR, nDCG@K, Precision@K and latency for cosine, Euclidean and Manhattan. Configure VECTOR_DISTANCE to the best supported Vertex metric (cosine or Euclidean; Manhattan is offline-only).

Provision Vector Search
Set at least GOOGLE_CLOUD_PROJECT, VECTOR_LOCATION, EMBEDDING_DIMENSION, and VECTOR_DISTANCE in .env, then run:

**python -m app.cli provision-vector-search**
This idempotent command creates or reuses:

A Tree-AH index configured with STREAM_UPDATE
A public Vector Search index endpoint
A deployed index and serving replicas
It prints VECTOR_INDEX_ID, VECTOR_INDEX_ENDPOINT_ID, and VECTOR_DEPLOYED_INDEX_ID. Copy those lines into .env before ingestion. Provisioning and deployment can take a substantial amount of time. A deployed index incurs ongoing serving charges even when it receives no queries; undeploy unused indexes in the Google Cloud console.

Ingest into Vertex AI Vector Search
After provisioning, embed and upsert the corpus:

**python -m app.cli ingest --data-dir data/indian_legal_law_data**
Ingestion is idempotent: stable SHA-256 chunk IDs are upserted. A local artifacts/manifest.jsonl metadata manifest is created so retrieved numeric vectors can be resolved to their legal text and citations. In production, place this manifest in durable shared storage (for example Cloud Storage/Firestore) and mount or download it before starting each API instance.

Embedding progress is checkpointed in artifacts/embedding_cache.jsonl. Interrupted or quota-limited runs resume from completed chunks. The default EMBEDDING_REQUESTS_PER_MINUTE=10 is deliberately conservative; set it to a value within your project's online_prediction_requests_per_base_model quota. If 429 errors persist at a low rate, request a quota increase in Google Cloud.

Run
**uvicorn app.main:app --reload**
Open http://localhost:8081. API docs are at http://localhost:8081/docs.

Evaluate
Retriever:

**python -m app.cli evaluate-retriever**
The command prints and saves a per-question report containing expected sections, retrieved Acts/sections, rank, relevance, raw Vector Search distance, Recall@K, Precision@K, MRR, nDCG, and latency in artifacts/retrieval_evaluation.json.

Inspect retrieval for any individual chatbot question:

**python -m app.cli diagnose-retrieval --question "How is gratuity determined?" --top-k 6**
Generator (calls Gemini and therefore incurs cost):

**python -m app.cli evaluate-generator**
The automated starter suite reports citation validity, citation coverage, expected-fact recall, refusal correctness, and latency. Extend it with an LLM-as-judge rubric for groundedness and answer relevance, then calibrate that judge against periodic human legal review.

Recommended production metric design:

Component	Metric	Why it matters
Retriever	Recall@K	Whether any lawyer-labelled relevant section was found
Retriever	MRR	How early the first relevant section appears
Retriever	nDCG@K	Whether all relevant sections are ordered well
Retriever	Precision@K	Context noise sent to Gemini
Retriever	p50/p95 latency	User experience and capacity planning
Generator	Citation validity	Cited labels exist in retrieved context
Generator	Citation coverage	Material claims have citations
Generator	Groundedness	Claims are entailed by cited excerpts
Generator	Answer relevance	The response directly resolves the HR question
Generator	Refusal correctness	Unsupported questions are safely declined
Generator	Legal-expert score	Correctness, completeness, currency, jurisdiction
System	End-to-end latency/cost	Production efficiency per answered question
Use lawyer-labelled queries as the primary test set, split by Act and question type. Track results by Act, state, employee category, and query complexity—not only a global average. Set release gates only after collecting a representative baseline; a practical initial target is Recall@5 ≥ 0.90, citation validity ≥ 0.99, groundedness ≥ 0.95, and zero critical legal errors in the expert sample.
