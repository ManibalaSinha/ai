from fastapi.testclient import TestClient

from app.main import app
from app.routes import upload
from app.services import rag
from app.utils.config import ModelUnavailableError

client = TestClient(app)


def test_root_health_check():
    response = client.get("/")

    assert response.status_code == 200
    assert "running" in response.json()["message"]


def test_ask_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(
        rag,
        "query_documents",
        lambda query, mode: {
            "answer": "A programming language.",
            "sources": ["Python is a programming language."],
            "prompt_tokens": 20,
            "completion_tokens": 5,
            "retrieved_chunks": 1,
        },
    )

    response = client.post("/ask", json={"query": "What is Python?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "A programming language."
    assert response.json()["sources"] == ["Python is a programming language."]
    assert response.json()["latency"] >= 0
    assert response.json()["prompt_tokens"] == 20
    assert response.json()["mode"] == "rag"


def test_ask_reports_missing_documents(monkeypatch):
    def no_documents(query, mode):
        raise rag.NoDocumentsError("No documents have been uploaded yet")

    monkeypatch.setattr(rag, "query_documents", no_documents)

    response = client.post("/ask", json={"query": "What is Python?"})

    assert response.status_code == 404
    assert response.json()["detail"] == "No documents have been uploaded yet"


def test_upload_saves_with_generated_name_and_ingests_file(monkeypatch, tmp_path):
    monkeypatch.setattr(upload, "UPLOAD_FOLDER", tmp_path)
    monkeypatch.setattr(upload.embeddings, "extract_text", lambda path: "sample document")
    monkeypatch.setattr(upload.embeddings, "chunk_text", lambda text: ["sample document"])
    monkeypatch.setattr(upload.vector_store, "add_chunks", lambda chunks: ["vector-7"])

    response = client.post(
        "/upload/",
        files={"file": ("../../notes.txt", b"sample document", "text/plain")},
    )

    assert response.status_code == 201
    assert response.json() == {
        "filename": "notes.txt",
        "chunks_added": 1,
        "vector_ids": ["vector-7"],
    }
    saved_files = list(tmp_path.iterdir())
    assert len(saved_files) == 1
    assert saved_files[0].name != "notes.txt"


def test_upload_rejects_unsupported_file_type():
    response = client.post(
        "/upload/",
        files={"file": ("script.py", b"print('not a document')", "text/x-python")},
    )

    assert response.status_code == 400


def test_upload_rejects_unreadable_pdf_and_removes_saved_file(monkeypatch, tmp_path):
    monkeypatch.setattr(upload, "UPLOAD_FOLDER", tmp_path)

    response = client.post(
        "/upload/",
        files={"file": ("broken.pdf", b"not a PDF", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded PDF could not be read"
    assert list(tmp_path.iterdir()) == []


def test_upload_rejects_text_with_invalid_encoding_and_removes_saved_file(monkeypatch, tmp_path):
    monkeypatch.setattr(upload, "UPLOAD_FOLDER", tmp_path)

    response = client.post(
        "/upload/",
        files={"file": ("broken.txt", b"\xff", "text/plain")},
    )

    assert response.status_code == 400
    assert "UTF-8" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_upload_reports_unavailable_local_model_and_removes_saved_file(monkeypatch, tmp_path):
    monkeypatch.setattr(upload, "UPLOAD_FOLDER", tmp_path)

    def unavailable_model(chunks):
        raise ModelUnavailableError(
            "Could not load local embedding model. Check the model installation."
        )

    monkeypatch.setattr(upload.embeddings, "extract_text", lambda path: "sample document")
    monkeypatch.setattr(upload.embeddings, "chunk_text", lambda text: ["sample document"])
    monkeypatch.setattr(upload.vector_store, "add_chunks", unavailable_model)

    response = client.post(
        "/upload/",
        files={"file": ("resume.pdf", b"pdf fixture", "application/pdf")},
    )

    assert response.status_code == 503
    assert "local embedding model" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


def test_ask_reports_unavailable_local_model(monkeypatch):
    def unavailable_model(query, mode):
        raise ModelUnavailableError(
            "Could not load local answer model. Check the model installation."
        )

    monkeypatch.setattr(rag, "query_documents", unavailable_model)

    response = client.post("/ask", json={"query": "What is AI?"})

    assert response.status_code == 503
    assert "local answer model" in response.json()["detail"]
