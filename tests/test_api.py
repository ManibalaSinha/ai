#verifies the FastAPI application’s health, question-answering, document-upload, and error-response behavior. It uses pytest monkeypatching to isolate tests from the real embedding model, RAG service, and vector database.

from fastapi.testclient import TestClient#Imports FastAPI’s test client.Where:** Used to create the module-level `client` object.Why:** It sends simulated HTTP requests to the FastAPI application without starting an external server.

from app.main import app#Imports the application instance.Where:** Used when creating `TestClient(app)`.Why:** Tests exercise the actual FastAPI routes registered by `app/main.py`.
from app.routes import upload# Imports the upload route module.Where:** Used to monkeypatch upload-folder and embedding behavior.Why:** Tests need to control local file storage and processing.
from app.services import rag#Imports the RAG service module.Where:** Used in RAG-related tests and monkeypatches.Why:** Tests replace `rag.query_documents()` to avoid loading models or searching real documents.
from app.utils.config import ModelUnavailableError#Imports the custom unavailable-model exception.Where:** Used in the model-failure tests.Why:** It allows tests to simulate local embedding or answer-model failures.
client = TestClient(app)#Creates a test HTTP client for the application.Where:** At module level.Why:** Every test function can reuse this client to send requests


def test_root_health_check():#Defines the root-endpoint test.Where:** In `tests/test_api.py`.Why:** It verifies that the application is running and returning its expected health message.
    response = client.get("/")# Sends an HTTP `GET` request to `/`.Where:** Inside `test_root_health_check()`.Why:** It executes the root route from `app/main.py`.

    assert response.status_code == 200#Checks that the root endpoint returns HTTP 200.Where:** Immediately after the request.Why:** HTTP 200 confirms that the application handled the request successfully.
    assert "running" in response.json()["message"]#Checks that the JSON message contains `"running"`.Where:** After the status-code assertion.Why:** It verifies that the response is the expected application-health message.

def test_ask_returns_answer_and_sources(monkeypatch):#Defines a successful `/ask`test.Where:** In `tests/test_api.py`.Why:** It verifies answer content, sources, latency, token usage, and query mode.
    monkeypatch.setattr(#Begins replacing `rag.query_documents()` with a test implementation.Where:** In `test_ask_returns_answer_and_sources()`.Why:** It prevents the test from loading real models or accessing real documents.
        rag,#Identifies the module containing the function to replace.Where:** The first argument to `monkeypatch.setattr()`.*Why:** It tells pytest which object owns `query_documents`.
        "query_documents",#Names the function attribute to replace.Where:** The second argument to `monkeypatch.setattr()`.*Why:** The test must replace the RAG entry point used by `/ask
        lambda query, mode: {#Creates a temporary query function and begins its return dictionary.Where:** In place of `rag.query_documents()`.Why:** It provides a deterministic RAG result without performing real retrieval or model inference.
            "answer": "A programming language.",#Defines the mocked generated answer.*Where:** In the lambda’s returned dictionary.*Why:** The test can verify that `/ask` exposes the answer unchanged.
            "sources": ["Python is a programming language."],#Defines one mocked source chunk.*Where:** In the lambda’s return value.Why:** The test verifies source propagation in the API response.
            "prompt_tokens": 20,#Defines mocked prompt-token usage.Where:** In the lambda’s return value.Why:** The test verifies that usage metadata is returned by `/ask`.
            "completion_tokens": 5,#Defines mocked completion-token usage.Where:** In the lambda’s return value.Why:** The test verifies the completion-token response field.
            "retrieved_chunks": 1,# Reports that one mocked document chunk was retrieved.Where:** In the lambda’s return value.Why:** It verifies that RAG retrieval metadata is exposed.
        },
    )

    response = client.post("/ask", json={"query": "What is Python?"})#Sends a POST request to `/ask`.Where:** Inside the successful `/ask` test.Why:** It tests the API’s query request and response behavior.

    assert response.status_code == 200#Checks that `/ask` succeeds.Where:** After the POST request.Why:** The mocked RAG result should produce HTTP 200.
    assert response.json()["answer"] == "A programming language."#Checks the answer returned in JSON.Where:** After the successful response.Why:** It verifies that the route returns the RAG-generated answer.
    assert response.json()["sources"] == ["Python is a programming language."]#Checks the returned source list.*Where:** After the response status check.*Why:** It verifies that source document text is passed through correctly.
    assert response.json()["latency"] >= 0#Checks that latency is non-negative.Where:** In the successful `/ask` test.*Why:** Request latency cannot be negative.
    assert response.json()["prompt_tokens"] == 20#Checks the reported prompt-token count.
*Where:** After response validation begins.
Why:** It verifies that `/ask` exposes the mocked usage value.
    assert response.json()["mode"] == "rag"#
Checks that the default mode is RAG.Where:** In the successful `/ask` test.Why:** The request does not specify a mode, so the API should default to `"rag"`.

def test_ask_reports_missing_documents(monkeypatch):#Defines a missing-document test.*Where:** In `tests/test_api.py`.Why:** It verifies that RAG’s no-document condition becomes HTTP 404.
    def no_documents(query, mode):#Defines a mocked RAG function that raises `NoDocumentsError`.Where:** Inside `test_ask_reports_missing_documents()`.Why:** It simulates a request made before documents have been uploaded.
        raise rag.NoDocumentsError("No documents have been uploaded yet")#Raises the no-document exception with an explanatory message.Where:** Inside `no_documents()`.Why:** It triggers the route’s `404` error handling.

    monkeypatch.setattr(rag, "query_documents", no_documents)#Replaces `rag.query_documents()` with `no_documents`.
**Where:** Inside the missing-document test.
*Why:** `/ask` should receive the simulated no-document exception.

    response = client.post("/ask", json={"query": "What is Python?"})#Sends a POST request to `/ask`.*Where:** After installing the mock function.*Why:** It exercises missing-document error handling.

    assert response.status_code == 404#Checks for HTTP 404.Where:** After the request.Why:** Missing uploaded documents should be reported as a not-found condition.
    assert response.json()["detail"] == "No documents have been uploaded yet"#Checks the exact missing-document message.Where:** In the 404 response.Why:** The test ensures callers receive useful error detail.

def test_upload_saves_with_generated_name_and_ingests_file(monkeypatch, tmp_path):#
**What:** Defines a successful upload test.*Where:** In `tests/test_api.py`.**Why:** It verifies filename generation, text extraction, chunking, vector storage, and cleanup behavior.
    monkeypatch.setattr(upload, "UPLOAD_FOLDER", tmp_path)#Redirects uploads into pytest’s temporary directory.*Where:** In the upload test.Why:** It prevents test files from being written into the application’s real upload folder.
    monkeypatch.setattr(upload.embeddings, "extract_text", lambda path: "sample document")#Replaces text extraction with a deterministic document string.Where:** In the upload test.Why:** It avoids real TXT or PDF parsing.
    monkeypatch.setattr(upload.embeddings, "chunk_text", lambda text: ["sample document"])#Replaces chunking with one fixed chunk.Where:** In the upload test.*Why:** It makes the expected chunk count predictable.
    monkeypatch.setattr(upload.vector_store, "add_chunks", lambda chunks: ["vector-7"])#Replaces vector insertion with a mocked result.Where:** In the upload test.*Why:** It avoids using ChromaDB and returning a known vector ID is enough for this test.

    response = client.post(#Begins constructing a multipart file-upload POST request.*Where:** In the successful upload test.Why:** It tests the `/upload/` endpoint with a real in-memory file payload
        "/upload/",#Specifies the upload endpoint.Where:** In `client.post()`.Why:** The request targets the upload route registered with `/upload`.
        files={"file": ("../../notes.txt", b"sample document", "text/plain")},#Supplies a filename, bytes, and MIME type.Where:** In the multipart request.Why:** It tests path sanitization and confirms that the route accepts plain text.
    )

    assert response.status_code == 201#Checks that upload succeeds.Where:** After the request.Why:** Document ingestion is expected to return HTTP 201.
    assert response.json() == {#Begins checking the complete success response.*Where:** After the status-code assertion.*Why:** It verifies every field in `UploadResponse`.
        "filename": "notes.txt",#Expects a sanitized filename.**Where:** In the expected response dictionary.*Why:** The route must remove directory components from `../../notes.txt`.
        "chunks_added": 1,#Expects one added chunk.Where:** In the expected response dictionary.Why:** The mocked chunking function returns one chunk.
        "vector_ids": ["vector-7"],#Expects the mocked vector ID.Where:** In the expected response dictionary.Why:** It verifies that vector-storage IDs reach the caller.
    }
    saved_files = list(tmp_path.iterdir())#Lists files written into the temporary upload directory.Where:** After checking the response.Why:** It verifies local file behavior.
    assert len(saved_files) == 1#Checks that exactly one file was saved.Where:** After listing the temporary directory.Why:** The upload route should create one file for one uploaded document.
    assert saved_files[0].name != "notes.txt"#Checks that the generated filename differs from the original name.*Where:** In the same upload test.Why:** Upload filenames are made unique to prevent collisions.

def test_upload_rejects_unsupported_file_type():#
Defines an unsupported-file upload test.Where:** In `tests/test_api.py`.Why:** It verifies that `.py` files are rejected.  response = client.post(#Begins an unsupported-file POST request.*Where:** Inside the unsupported-file test.Why:** It sends an executable source file through `/upload/`.
        "/upload/",#Targets the upload endpoint.Where:** In `client.post()`.*Why:** It exercises the route’s file-type validation.
        files={"file": ("script.py", b"print('not a document')", "text/x-python")},#Sends a `.py` file with Python content.Where:** In the multipart payload.Why:** `.py` is not a supported TXT or PDF document format.
    )

    assert response.status_code == 400#Checks for HTTP 400.Where:** After the response.Why:** Unsupported file types are client input errors.


def test_upload_rejects_unreadable_pdf_and_removes_saved_file(monkeypatch, tmp_path):#Defines an unreadable-PDF test.*Where:** In `tests/test_api.py`.*Why:** It verifies both parsing failure and cleanup behavior.
    monkeypatch.setattr(upload, "UPLOAD_FOLDER", tmp_path)#Redirects saved files to the temporary directory.Where:** In the unreadable-PDF test.Why:** The test can then confirm that cleanup leaves no file behind.
    response = client.post(#Begins the unreadable-PDF request.Where:** Inside the cleanup test.Why:** It submits invalid PDF bytes.
        "/upload/",#Targets `/upload/`.Where:** In `client.post()`.Why:** It exercises PDF extraction and error handling.
        files={"file": ("broken.pdf", b"not a PDF", "application/pdf")},#Sends invalid PDF bytes with a `.pdf` filename.Where:** In the multipart payload.*Why:** It forces PDF parsing to fail.
    )

    assert response.status_code == 400#Checks for HTTP 400.Where:** After the response.Why:** A malformed uploaded document is invalid client input.
    assert response.json()["detail"] == "The uploaded PDF could not be read"#Checks the PDF error detail.Where:** In the 400 response.Why:** It verifies that the route exposes a useful parsing error.
    assert list(tmp_path.iterdir()) == []#Checks that the temporary upload folder is empty.Where:** After error validation.Why:** The route should delete the saved file after processing fails.


def test_upload_rejects_text_with_invalid_encoding_and_removes_saved_file(monkeypatch, tmp_path):#Defines an invalid-UTF-8 TXT test.
Where:** In `tests/test_api.py`.Why:** It verifies decoding validation and cleanup.
    monkeypatch.setattr(upload, "UPLOAD_FOLDER", tmp_path)# Redirects the upload folder to pytest temporary storage.Where:** In this upload test.Why:** It allows file-cleanup verification.

    response = client.post(#Begins the invalid-text upload request.Where:** Inside the invalid-encoding test.Why:** It submits a TXT file containing invalid UTF-8 bytes
        "/upload/",#Targets `/upload/`.Where:** In `client.post()`.Why:** It exercises TXT extraction validation.
        files={"file": ("broken.txt", b"\xff", "text/plain")},#Sends invalid UTF-8 byte `0xff` in a `.txt` file.Where:** In the multipart payload.Why:** It forces `UnicodeDecodeError` during extraction.
    )

    assert response.status_code == 400#Checks for HTTP 400.Where:** After the response.Why:** Invalid text encoding is an invalid upload request.
    assert "UTF-8" in response.json()["detail"]#**What:** Checks that the error explains the encoding requirement.Where:** In the 400 response.Why:** Callers should know to upload UTF-8 text.
    assert list(tmp_path.iterdir()) == []#Checks that no file remains after failure.Where:** After the text-encoding assertions.*Why:** The route must remove saved uploads when ingestion fails.


def test_upload_reports_unavailable_local_model_and_removes_saved_file(monkeypatch, tmp_path):#Defines an unavailable embedding-model test.Where:** In `tests/test_api.py`.Why:** It verifies HTTP 503 behavior and file cleanup.
    monkeypatch.setattr(upload, "UPLOAD_FOLDER", tmp_path)#Redirects upload storage to temporary storage.Where:** In the model-unavailability test.Why:** It allows the test to verify cleanup after model failure.

    def unavailable_model(chunks):#**What:** Defines a mocked vector-store function.Where:** Inside the unavailable-model test.Why:** It simulates the embedding model becoming unavailable during ingestion.
        raise ModelUnavailableError(
            "Could not load local embedding model. Check the model installation."
        )#Begins raising the unavailable-model exception.Where:** Inside `unavailable_model()`.Why:** It exercises upload error handling for local model failures.

 
    monkeypatch.setattr(upload.embeddings, "extract_text", lambda path: "sample document")#Mock-extracts one document string.
Where:** In the unavailable-model test.Why:** It lets processing reach vector insertion before failure.
    monkeypatch.setattr(upload.embeddings, "chunk_text", lambda text: ["sample document"])#Mock-returns one document chunk.
Where:** In the unavailable-model test.Why:** It provides predictable input to the mocked vector insertion.
    monkeypatch.setattr(upload.vector_store, "add_chunks", unavailable_model)#Replaces vector insertion with the failing mock.
Where:** In the unavailable-model test.Why:** It simulates model failure after extraction and chunking.

    response = client.post(# Begins the upload request that will trigger model failure.Where:** In the unavailable-model test.Why:** It tests the complete upload route.
        "/upload/",#Targets the upload endpoint.Where:** In `client.post()`.Why:** It exercises `/upload/` error handling.
        files={"file": ("resume.pdf", b"pdf fixture", "application/pdf")},
    )#Sends an in-memory PDF-style filename and payload.Where:** In the multipart request.Why:** It reaches vector insertion where the mocked model failure occurs.
    assert response.status_code == 503#Checks for HTTP 503.Where:** After the upload response.Why:** An unavailable local model is a temporary service issue.
    assert "local embedding model" in response.json()["detail"]#Checks that the error identifies the embedding model.Where:** In the 503 response.Why:** It confirms that useful model-failure information reaches callers.
    assert list(tmp_path.iterdir()) == []#Checks that the uploaded file was removed.
Where:** After the response assertions.Why:** A failed upload must not leave a saved file behind.


def test_ask_reports_unavailable_local_model(monkeypatch):#Defines an unavailable answer-model test.Where:** In `tests/test_api.py`.*Why:** It verifies `/ask` returns HTTP 503 when the language model cannot load.
    def unavailable_model(query, mode):#**What:** Defines a mocked RAG function that raises `ModelUnavailableError`.Where:** Inside `test_ask_reports_unavailable_local_model()`.
Why:** It simulates a model-loading failure in the `/ask` RAG call.
        raise ModelUnavailableError(#Begins raising the unavailable-model exception.Where:** Inside `unavailable_model()`.Why:** It triggers `/ask`’s model-unavailability error handling.
            "Could not load local answer model. Check the model installation."
        )#Supplies the simulated answer-model error.Where:** In `ModelUnavailableError`.Why:** It identifies failure of the local language-model service.
    monkeypatch.setattr(rag, "query_documents", unavailable_model)#Replaces `rag.query_documents()` with the failing mock.Where:** In the answer-model test.*Why:** It ensures `/ask` encounters model failure without loading the real model.

    response = client.post("/ask", json={"query": "What is AI?"})# Sends a POST request to `/ask`.Where:** After installing the mock.Why:** It tests `/ask` with a simulated unavailable answer model.

    assert response.status_code == 503#Checks for HTTP 503.Where:** After the request.Why:** The answer model is unavailable, so the service should report temporary unavailability.
    assert "local answer model" in response.json()["detail"]#Checks the model-failure message.
Where:** In the 503 response.Why:** It confirms that callers receive an answer-model-specific error.