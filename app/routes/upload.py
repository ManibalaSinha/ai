#It validates file names and size, saves the document, extracts and chunks its text, stores chunks in the vector database, and returns the filename, chunk count, and vector IDs. It also cleans up failed uploads and handles model, validation, filesystem, and unexpected errors with appropriate HTTP responses.
import logging#Imports Python’s logging module.Where: At the start of the upload route module.Why: Allows the application to record errors and operational information.
import os#Imports Python’s operating-system interface module.Where: At the start of the module.Why: It reads environment variables with os.getenv().
from pathlib import Path#Imports the Path class.Where: At the start of the module.Why: Provides safe, readable filesystem path operations.
from uuid import uuid4#Imports the uuid4 function.Where: At the start of the module.Why: Generates a unique random name for each uploaded file.
from fastapi import APIRouter, File, HTTPException, UploadFile#Imports FastAPI classes and decorators used by the endpoint.Where: After the standard-library imports.Why: APIRouter defines routes, UploadFile represents uploaded files, File marks an endpoint parameter as a file upload, and HTTPException sends HTTP errors.
from starlette.concurrency import run_in_threadpool#Imports Starlette’s thread-pool helper.Where: With the framework imports.Why: Runs blocking filesystem and embedding operations without blocking the asynchronous server
from app.model.schemas import UploadResponse#Imports the UploadResponse Pydantic model.Where: From the application’s model package.Why: Validates and defines the structure of the successful API response.
from app.services import embeddings, vector_store#Imports the embedding and vector-storage modules.Where: From the application’s services package.Why: The first extracts text and creates chunks; the second stores chunks and returns vector IDs.
from app.utils.config import ModelUnavailableError#Imports the custom model-unavailability exception.Where: From the application configuration utilities.Why: The route can specifically detect unavailable embedding or language models.
logger = logging.getLogger(__name__)#Creates a logger named after this Python module.Where: At module level.Why: Log records identify the source as this upload-route module.
router = APIRouter()#Creates a FastAPI router.Where: At module level.Why: The upload endpoint is registered with this router instead of directly on the main app.
UPLOAD_FOLDER = Path(os.getenv("UPLOAD_FOLDER", "uploaded_docs"))#Determines the upload directory.Where: At module level.Why: It uses the UPLOAD_FOLDER environment variable when configured, otherwise it uses uploaded_docs.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024#Defines the maximum upload size as 10 MiB.Where: At module level.Why: 1024 * 1024 is one MiB, and the value is reused for validation.
ALLOWED_EXTENSIONS = {".txt", ".pdf"}#Creates a set containing accepted file extensions.Where: At module level.Why: The route can quickly allow only plain text and PDF uploads.
def _ingest_file(file_path: Path) -> list[str]:#Defines a synchronous helper that ingests an uploaded file and returns a list of vector IDs.Where: app/routes/upload.py, line 16.Why: Centralizes text extraction, chunking, and vector storage outside the async HTTP endpoint.
    text = embeddings.extract_text(str(file_path))#Extracts text from the file and converts the Path to a string.Where: Inside _ingest_file.Why: The first argument is passed to the embedding service, which expects a filesystem path string.
    if not text.strip():#Checks whether extracted text contains only whitespace or is empty.Where: After text extraction.Why: Prevents an empty or unreadable document from being stored.
        raise ValueError("The uploaded document contains no extractable text")#Raises a ValueError with a user-facing message.Where: Inside the empty-text check.Why: The upload endpoint catches this exception and returns an HTTP 400 error.
    chunks = embeddings.chunk_text(text)#Splits the extracted text into smaller chunks.Where: Inside _ingest_file.Why: Vector databases normally store content in manageable chunks instead of the entire document.
    return vector_store.add_chunks(chunks)#Sends the text chunks to the vector store and returns its generated vector IDs.Where: Inside _ingest_file(), line 21.Why: Vector storage completes the ingestion process and provides IDs the API can return to the caller.

@router.post("/", status_code=201, response_model=UploadResponse)#Registers the function as a FastAPI POST endpoint.Where: Immediately above upload_document.Why: Requests to the router’s / path create a resource, return status 201, and serialize the response through UploadResponse.
async def upload_document(file: UploadFile = File(...)):#Defines the asynchronous upload endpoint.Where: Under the route decorator.Why: file is required and FastAPI treats it as an uploaded file.
    filename = Path(file.filename or "").name#Converts the client filename to a Path and extracts only its final name.Where: At the start of upload_document.Why: It removes any client-provided directory or path components for security.
    extension = Path(filename).suffix.lower()#Gets the filename extension and converts it to lowercase.Where: After filename extraction.Why: Lowercasing makes .PDF validate the same as .pdf
    if not filename or extension not in ALLOWED_EXTENSIONS:#Checks that a filename exists and has an allowed extension.Where: After filename and extension extraction.Why: Rejects missing names and unsupported file types before processing.
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported")#Raises an HTTP 400 exception.Where: Inside the filename-validation condition.Why: It tells the caller that only .txt and .pdf uploads are accepted.

    content = await file.read(MAX_UPLOAD_BYTES + 1)#Reads up to 10 MiB plus one byte asynchronously.Where: After filename validation.Why: Reading one extra byte lets the route detect whether the file exceeds the limit.
    if not content:#Checks whether no file data was read.Where: After reading the upload.Why: An empty upload should be rejected as invalid input.
        raise HTTPException(status_code=400, detail="The uploaded file is empty")#Returns HTTP 400 for an empty upload.Where: Inside the empty-content check.Why: The API clearly identifies that the file has no content.
    if len(content) > MAX_UPLOAD_BYTES:#Checks whether the content exceeds 10 MiB.Where: After the empty-content check.Why: The extra byte read makes this check possible.
        raise HTTPException(status_code=413, detail="The uploaded file exceeds the 10 MB limit")#Raises HTTP 413, meaning the payload is too large.Where: Inside the size-limit check.Why: It informs the caller that the upload exceeds the configured limit.

    file_path = UPLOAD_FOLDER / f"{uuid4().hex}{extension}"#Creates a safe destination path for the upload.Where: After content validation.Why: A UUID prevents filename collisions, and the original extension is preserved for text/PDF extraction.
    try:#Starts a block that catches and converts processing errors.Where: Before directory creation and file processing.Why: It ensures partial uploads are deleted and consistent HTTP errors are returned.
        UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)#Creates the upload directory if it does not exist.Where: Inside the protected processing block.Why: parents=True creates missing parent directories and exist_ok=True prevents an error if the directory already exists.
        await run_in_threadpool(file_path.write_bytes, content)#Writes the uploaded bytes to disk using a thread pool.Where: Inside the processing block.Why: write_bytes is blocking, so it is offloaded to avoid freezing the asynchronous event loop.
        vector_ids = await run_in_threadpool(_ingest_file, file_path)#What: Runs _ingest_file(file_path) in a worker thread and stores the returned IDs in vector_ids.Where: Inside upload_document(), line 40.Why: Text extraction and vector operations can block; the thread pool prevents them from blocking FastAPI’s async event loop.
    except ModelUnavailableError as exc:#Catches a custom exception indicating that a required model is unavailable.Where: In the processing exception chain.Why: Allows the route to return a more specific service-unavailable response.
        file_path.unlink(missing_ok=True)#Deletes the saved upload if it exists.Where: Inside the model-unavailable handler.Why: It prevents leaving a partial or unusable file on disk.
        logger.exception("Local model unavailable during document upload")#Logs an error with the current exception traceback.Where: Inside the model-unavailable handler.Why: It records the local model failure for diagnostics.
        raise HTTPException(status_code=503, detail=str(exc)) from exc#Converts the model exception into an HTTP 503 response.Where: In the model-unavailable handler.Why: HTTP 503 means the service is temporarily unavailable, and str(exc) exposes the model’s error detail.
    except ValueError as exc:#Catches invalid-content or invalid-value errors.Where: In the processing exception chain.Why: _ingest_file raises ValueError when extracted text is empty.
        file_path.unlink(missing_ok=True)#Deletes the saved upload.Where: Inside the ValueError handler.Why: The invalid document is not useful after ingestion fails.
        raise HTTPException(status_code=400, detail=str(exc)) from exc#Returns an HTTP 400 response containing the validation error.Where: In the ValueError handler.Why: The uploaded document is invalid or missing extractable text.
    except OSError as exc:#Catches filesystem and operating-system errors.Where: In the processing exception chain.Why: These errors cover directory creation and file-write failures.
        file_path.unlink(missing_ok=True)#Attempts to clean up the uploaded file.Where: Inside the OSError handler.Why: Prevents a partial file remaining after a storage failure.
        logger.exception("Could not save uploaded document")#Logs the storage failure with traceback details.Where: Inside the OSError handler.Why: Helps administrators diagnose upload-storage problems.
        raise HTTPException(#Starts construction of an HTTP 500 exception.Where: In the OSError handler.Why: The caller receives a server-side storage error rather than an internal exception.
            status_code=500,#Sets HTTP status code 500.where,Why: The error is internal server storage failure.
            detail="Could not save the uploaded document. Check server upload storage.",#Defines the response message.Where: In the HTTP 500 exception.Why: Explains that the server could not store the document and suggests the relevant system area.
        ) from exc#Returns the HTTP exception while preserving the original OSError as its cause.Where: At the end of the exception construction.Why: It supports debugging and exception chaining.
    except Exception:#Catches any other unexpected exception.Where: As the final exception handler.Why: Prevents partial files from surviving and ensures unexpected failures are logged.
        file_path.unlink(missing_ok=True)#Deletes the saved file after an unexpected processing failure.Where: Inside the generic exception handler.Why: The upload did not complete successfully.
        logger.exception("Unexpected error while processing document upload")#Logs the unexpected exception and traceback.Where: Inside the generic exception handler.Why: Captures diagnostic information for code or service failures.
        raise#Re-raises the original exception.Where: At the end of the generic exception handler.Why: It avoids hiding unexpected failures behind a generic or misleading HTTP response; FastAPI will handle or expose the server error.
    return {#Starts constructing the successful JSON response dictionary.Where: After processing completes successfully.Why: The dictionary is converted by FastAPI according to UploadResponse.
        "filename": filename,#Includes the original sanitized filename.Where: In the response dictionary.Why: Lets the caller confirm which document was uploaded.
        "chunks_added": len(vector_ids),#Calculates and includes the number of stored chunks.Where: In the response dictionary.Why: It gives a count of successfully indexed chunks rather than returning internal chunk objects.
        "vector_ids": vector_ids,#Includes the IDs returned by the vector store.Where: In the response dictionary.Why: The caller receives references to the newly stored vectors.
    }
