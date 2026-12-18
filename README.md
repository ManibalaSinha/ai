# AI Document Search API

FastAPI document Q&A using local Hugging Face models and persistent Chroma
vector storage. RAG retrieval uses cosine similarity, configurable top-K and
relevance filtering, token-aware chunking, and a model-tokenized context budget.

## Run locally

```bash
python3.12 -m venv .venv-local
source .venv-local/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs`. The first run downloads
`sentence-transformers/all-MiniLM-L6-v2` for embeddings and
`google/flan-t5-small` for answers. Both models run locally.

Upload TXT or PDF documents (maximum 10 MB):

```bash
curl -X POST http://127.0.0.1:8000/upload/ \
  -F 'file=@animal.txt;type=text/plain'
```

Ask with RAG (default) or explicitly bypass retrieval for a direct completion:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"What does the document say?","mode":"rag"}'

curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"Explain this concept generally","mode":"direct"}'
```

Responses include measured latency, prompt/completion token counts, retrieval
mode, and the number of chunks actually sent to the model. RAG returns 404 when
there are no documents or none meet the relevance threshold, and 422 if the
prompt cannot fit the configured model input budget.

## Retrieval configuration

| Environment variable | Default | Purpose |
| --- | ---: | --- |
| `CHROMA_DB_PATH` | `chroma_db` | Persistent embedded Chroma data directory |
| `RAG_TOP_K` | `5` | Maximum cosine-nearest chunks considered (max `100`) |
| `RAG_MIN_SIMILARITY` | `0` | Minimum cosine similarity for a chunk to be used (`-1` to `1`) |
| `RAG_MAX_INPUT_TOKENS` | `384` | Maximum complete prompt tokens passed to the answer model |
| `CHUNK_SIZE` | `220` | Embedding-model tokens per document chunk (max `254`) |
| `CHUNK_OVERLAP` | `40` | Overlap tokens between adjacent chunks |
| `MAX_NEW_TOKENS` | `128` | Generation output limit |
| `UPLOAD_FOLDER` | `uploaded_docs` | Uploaded source files directory |

Embedding is batched in bounded batches to reduce ingestion overhead. The
application is configured as a single API process using embedded Chroma; use a
Chroma server deployment and a coordinated storage strategy before scaling to
multiple API replicas.

## Container

```bash
docker compose up --build
```

The Compose service exposes port 8000 and persists the Chroma database and
uploads, plus the Hugging Face model cache, in named volumes. Set retrieval
options in a `.env` file or in the environment before starting Compose.

The API currently exposes explicit `rag` and `direct` modes. There are no
external API integrations in this repository; add named, allowlisted tool
handlers before routing requests to third-party services rather than accepting
arbitrary user-supplied URLs.

## Benchmark

Run the local synthetic retrieval benchmark after the model downloads:

```bash
PYTHONPATH=. python scripts/benchmark_retrieval.py --sizes 100 1000 --top-k 5
```

It reports indexing time, median and p95 query latency (including query
embedding), Recall@K against three known-answer workloads, and average retrieved
context tokens. Run on the same host and model cache when comparing parameter
changes; the first model load and hardware strongly affect latency. The script
uses a temporary Chroma database and removes it when finished.

## Retrieval design references

- [Chroma collection configuration](https://docs.trychroma.com/docs/collections/configure):
  select cosine distance for semantic text vectors and tune HNSW recall/latency
  for the expected corpus.
- [Hugging Face tokenizer documentation](https://huggingface.co/docs/transformers/main_classes/tokenizer):
  tokenize and budget inputs in model tokens rather than estimating from words;
  batch tokenization where ingestion throughput matters.

These settings are intentionally conservative defaults, not universal
benchmarked optima. Use the included workload harness to tune them on the target
corpus and hardware.
