import logging
import os
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.model.schemas import UploadResponse
from app.services import embeddings, vector_store
from app.utils.config import ModelUnavailableError

logger = logging.getLogger(__name__)
router = APIRouter()
UPLOAD_FOLDER = Path(os.getenv("UPLOAD_FOLDER", "uploaded_docs"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".txt", ".pdf"}


def _ingest_file(file_path: Path) -> list[int]:
    text = embeddings.extract_text(str(file_path))
    if not text.strip():
        raise ValueError("The uploaded document contains no extractable text")
    chunks = embeddings.chunk_text(text)
    return vector_store.add_chunks(chunks)


@router.post("/", status_code=201, response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()
    if not filename or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The uploaded file exceeds the 10 MB limit")

    file_path = UPLOAD_FOLDER / f"{uuid4().hex}{extension}"
    try:
        UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        await run_in_threadpool(file_path.write_bytes, content)
        vector_ids = await run_in_threadpool(_ingest_file, file_path)
    except ModelUnavailableError as exc:
        file_path.unlink(missing_ok=True)
        logger.exception("Local model unavailable during document upload")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        file_path.unlink(missing_ok=True)
        logger.exception("Could not save uploaded document")
        raise HTTPException(
            status_code=500,
            detail="Could not save the uploaded document. Check server upload storage.",
        ) from exc
    except Exception:
        file_path.unlink(missing_ok=True)
        logger.exception("Unexpected error while processing document upload")
        raise

    return {
        "filename": filename,
        "chunks_added": len(vector_ids),
        "vector_ids": vector_ids,
    }