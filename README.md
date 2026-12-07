# rag-agent-service

Small RAG service: FastAPI + LangGraph + pgvector. Runs with **no API key** (extractive answer); uses Claude when `ANTHROPIC_API_KEY` is set. Written from scratch (no template).

## Problem
Answer questions from a document set with retrieval you can measure, and see where time goes per node.

## Architecture
```mermaid
flowchart LR
  C[Client] -->|POST /ask| A[FastAPI]
  A --> G{LangGraph}
  G --> R[retrieve node] -->|cosine <=>| P[(Postgres + pgvector)]
  R --> N[generate node]
  N -->|key set| L[Claude]
  N -->|no key| X[extractive: top chunk]
  G -->|answer + hits + trace| C
```

## Trade-offs
- Embedder is a deterministic hashed bag-of-words/bigrams (256-dim): zero downloads, reproducible CI, but weaker than a neural model. Replace `app/embed.py` for production.
- No ANN index: 10-chunk corpus, exact scan is fine. Add HNSW past ~100k rows.
- Tracing is in-state spans (node, ms) returned in the response; swap for OpenTelemetry if needed.

## Run
```bash
docker compose up --build
curl -XPOST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"what is a circuit breaker"}'
python eval/run_eval.py   # hit@1 / hit@3 on eval/golden.json
```

## Numbers (from CI)
Measured in GitHub Actions (10-question golden set, 10-chunk corpus, extractive mode): **hit@1 = 1.00, hit@3 = 1.00, mean in-graph latency 11.2 ms**. Small corpus, so treat as a regression gate, not a benchmark.
