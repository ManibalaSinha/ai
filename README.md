# AI Document Search API

## Configure and run

The API uses local Hugging Face Transformers models for embeddings and answer
generation; no API key is required. The first run downloads the models from
Hugging Face and stores them in the local model cache.

```bash
cd /path/to/ai-api
python3.12 -m venv .venv-local
source .venv-local/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the endpoints.

## Document workflow

1. `POST /upload/` with a TXT or PDF file (maximum 10 MB). For example:

   ```bash
   curl -X POST http://127.0.0.1:8000/upload/ \
     -F 'file=@animal.txt;type=text/plain'
   ```

   Do not set `Content-Type` manually; `curl -F` adds the multipart boundary
   required by the API.
2. `GET /search/?query=...` or `POST /ask` with `{"query": "..."}`.

The first upload downloads `sentence-transformers/all-MiniLM-L6-v2` for local
embeddings. The first question downloads `google/flan-t5-small` for local answer
generation. Both run on your computer and require no paid API. The models need
an internet connection for their initial download; later runs use the local
cache. A failed upload is not indexed, so upload it again after resolving the
reported error. The requirements keep Transformers on version 4, which supports
the Flan-T5 text-to-text pipeline used by the answer model.
# ai-core
