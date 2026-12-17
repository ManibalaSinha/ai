import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.services import embeddings, vector_store
from app.utils.config import ModelUnavailableError


def test_chunk_text_overlaps_adjacent_chunks():
    chunks = embeddings.chunk_text(
        "alpha bravo charlie delta echo foxtrot golf",
        chunk_size=4,
        overlap=1,
    )

    assert chunks == [
        "alpha bravo charlie delta",
        "delta echo foxtrot golf",
    ]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (5, -1), (5, 5)],
)
def test_chunk_text_rejects_invalid_sizes(chunk_size, overlap):
    with pytest.raises(ValueError):
        embeddings.chunk_text("some words", chunk_size=chunk_size, overlap=overlap)


def test_local_answer_generator_returns_generated_text(monkeypatch):
    from app.services import llm_service

    class FakeGenerator:
        def __call__(self, prompt, **kwargs):
            assert prompt == "Answer from context"
            assert kwargs == {"max_new_tokens": 128, "truncation": True}
            return [{"generated_text": "  A local answer.  "}]

    monkeypatch.setattr(llm_service, "_generator", FakeGenerator())

    assert llm_service.call_llm("Answer from context") == "A local answer."


def test_local_answer_generator_reports_removed_pipeline_task(monkeypatch):
    from app.services import llm_service

    def removed_task(task, model):
        raise KeyError("task removed")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(pipeline=removed_task),
    )
    monkeypatch.setattr(llm_service, "_generator", None)

    with pytest.raises(ModelUnavailableError, match="Could not load local answer model"):
        llm_service._load_generator()


def test_vector_search_ranks_by_cosine_similarity_and_reuses_matrix(monkeypatch):
    monkeypatch.setattr(
        vector_store,
        "_normalized_vectors",
        np.empty((0, 0), dtype=np.float32),
    )
    monkeypatch.setattr(vector_store, "_metadata", [])
    fake_embeddings = {
        "first": [1.0, 0.0],
        "second": [0.0, 1.0],
        "question": [0.8, 0.2],
    }
    monkeypatch.setattr(
        embeddings,
        "embed_text",
        lambda text: fake_embeddings[text],
    )

    assert vector_store.add_chunks(["first", "second"]) == [0, 1]
    cached_matrix = vector_store._normalized_vectors

    results = vector_store.search_vector("question", top_k=2)
    repeated_results = vector_store.search_vector("question", top_k=2)

    assert [chunk for chunk, _ in results] == ["first", "second"]
    assert results == repeated_results
    assert vector_store._normalized_vectors is cached_matrix
