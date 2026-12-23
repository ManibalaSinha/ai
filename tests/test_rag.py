#contains unit tests for the RAG text-chunking, local model loading, and vector-search components. It uses controlled fake data and monkeypatching so tests run without downloading ML models or producing real embeddings.

from types import SimpleNamespace#creates a lightweight fake module containing only `pipeline`.

import pytest#pytest` provides test discovery, exceptions, parameterization, and monkeypatch fixtures.

from app.services import embeddings, rag, vector_store#Imports the real `embeddings` and `vector_store` modules so their behavior can be tested or patched.
from app.utils.config import ModelUnavailableError#allowing the test to verify that model-loading failures use the correct application exception.

class WhitespaceTokenizer:#Defines a fake tokenizer class. | Test file. | Avoids downloading a real tokenizer.
    def encode(self, text, add_special_tokens=False):#Defines a method to convert text into tokens. | Inside the class. | Simulates tokenization.      

        return text.split()#Splits text at whitespace. | Inside encode().  | Makes each word one predictable token.

    def decode(self, tokens, **kwargs):#Defines a method to convert tokens back into text. | Inside the class. | Simulates decoding.
        return " ".join(tokens)#Joins tokens using spaces. | Inside decode(). | Reconstructs readable text.

def test_chunk_text_overlaps_adjacent_chunks(monkeypatch):#Defines a chunk-overlap test. | Test module. | Verifies that neighboring chunks share expected text at their boundaries.
    monkeypatch.setattr(#Replaces an attribute temporarily.  | Pytest. | Prevents real model loading.
        embeddings,#embeddings| Target module.
        "_load_model",#"_load_model"| Attribute being replaced.
        lambda: (None, WhitespaceTokenizer(), None),#lambda:| Defines a small anonymous function.Python.|Provides a fake return value.None|First returned value.
    )

    chunks = embeddings.chunk_text(#Calls the real chunking function and stores its result in `chunks`. | `app/services/embeddings.py`. | Produces the data that the assertion later validates.
        "alpha bravo charlie delta echo foxtrot golf",#Supplies seven input words. | First argument to `chunk_text()`. | Provides a simple, predictable text example. |

        chunk_size=4,#Sets the chunk length to four words. | Chunking function configuration. | Creates the first chunk: `alpha bravo charlie delta`.
        overlap=1,
    )#Sets the overlap to one word. | Chunking function configuration. | Makes the next chunk start with `delta`, preserving boundary context.

    assert chunks == [#Starts the exact-result assertion. | Test module. | Ensures chunking does not produce missing, extra, or wrongly overlapped chunks.
        "alpha bravo charlie delta",#Defines the expected first chunk. | Expected result list. | Confirms the first four words are preserved
        "delta echo foxtrot golf",
    ]#Defines the expected second chunk. | Expected result list. | Confirms the overlap and second-word window are correct.

@pytest.mark.parametrize(#Registers a pytest parameterized test. | Applied to `test_chunk_text_rejects_invalid_sizes`. | Runs the test once for every invalid configuration in the list.
    ("chunk_size", "overlap"),#Names the two test parameters. | Parameter declaration. | Maps values into the function arguments with the same names.
    [(0, 0), (5, -1), (5, 5)],#Provides invalid parameter combinations. | Parameterized test data. | Tests zero chunk size, negative overlap, and overlap equal to chunk size
)
def test_chunk_text_rejects_invalid_sizes(chunk_size, overlap):#Defines the invalid-size test and accepts parameter values. | Test module. | Verifies that invalid chunk configurations fail rather than produce broken chunks.
    with pytest.raises(ValueError):#Starts an assertion that the following code must raise `ValueError`. | Test context manager. | Confirms an invalid configuration is handled through normal Python validation.
        embeddings.chunk_text("some words", chunk_size=chunk_size, overlap=overlap)#Calls chunking with the invalid parameter pair. | Real `embeddings.chunk_text()` function. | Verifies that invalid arguments trigger the exception expected by the test

def test_local_answer_generator_returns_generated_text(monkeypatch):#Defines the answer-generation test. | Receives pytest’s `monkeypatch` fixture. | Tests response processing without downloading or loading a real LLM.
    from app.services import llm_service#Imports the local LLM module inside the test. | `app/services/llm_service.py`. | Keeps this dependency local and makes monkeypatching straightforward.

    class FakeTokenizer:#creates a fake tokenizer.
        def encode(self, text, **kwargs):#simulates converting text to tokens.**kwargs`: accepts additional keyword arguments without needing to use them.
            return text.split()#separates words.where,Why? test does not need a real tokenizer.

    class FakeGenerator:#Creates a stand-in for the Hugging Face pipeline. | Inside the test. | Simulates only the generation behavior needed by `call_llm()`.
        tokenizer = FakeTokenizer()# Attaches the fake tokenizer.    | Provides the tokenizer interface expected by the service.

        def __call__(self, prompt, **kwargs):#Implements the callable behavior of the fake generator. | Fake object. | Allows `llm_service.call_llm()` to call it as a pipeline function.
            assert prompt == "Answer from context"#Checks the prompt passed by `call_llm()`. | Inside the fake generator. | Ensures the caller sends the expected prompt unchanged.
            assert kwargs == {"max_new_tokens": 128, "truncation": False}#Checks the generation options. | Inside the fake generator. | Confirms token limits and truncation settings remain correct.
            return [{"generated_text": "  A local answer.  "}]#Returns the model-like response structure with extra whitespace. | Fake generator return value. | Tests extraction and whitespace trimming separately from model generation.

    monkeypatch.setattr(llm_service, "_generator", FakeGenerator())#Replaces `_generator` with the fake callable. | In-memory test state. | Prevents `call_llm()` from loading the real local model.

    assert llm_service.call_llm("Answer from context") == "A local answer."#Calls the real wrapper and checks its processed output. | `llm_service.call_llm()`. | Verifies that the wrapper extracts and trims `generated_text

def test_local_answer_generator_reports_removed_pipeline_task(monkeypatch):#Defines a test for an unavailable Transformers pipeline task. | Test module. | Ensures a low-level model-loading failure becomes an application error.
    from app.services import llm_service#Imports the LLM module. | `app/services/llm_service.py`. | Gives the test access to `_load_generator()`.
    def removed_task(task, model):#Defines a fake pipeline-loading function. | Inside the test. | Simulates Transformers rejecting a requested pipeline task or model.
        raise KeyError("task removed")#Raises a representative pipeline failure. | Fake `pipeline` function. | Exercises `llm_service` error handling for `KeyError`.
    monkeypatch.setitem(#Starts temporary insertion into `sys.modules`. | pytest monkeypatch fixture. | Replaces the imported module only for this test.
        __import__("sys").modules,#Identifies Python’s module registry as the target. | System module dictionary. | Allows the test to replace `transformers` as if it were imported.
        "transformers",#Names the module to replace. | Module registry key. | `_load_generator()` performs `from transformers import pipeline` from this entry.
        SimpleNamespace(pipeline=removed_task),#Creates a fake module-like object exposing `pipeline`. | Temporary `transformers` replacement. | Its `pipeline` function raises `KeyError`, simulating the removed task.
    )
    monkeypatch.setattr(llm_service, "_generator", None)#Resets the cached local generator. | `llm_service` module state. | Forces `_load_generator()` to attempt loading again. 
    with pytest.raises(ModelUnavailableError, match="Could not load local answer model"):#Requires `_load_generator()` to raise `ModelUnavailableError` with matching text. | Test context manager. | Verifies low-level model errors are converted into an informative application exception.
        llm_service._load_generator()#Calls the real model-loading function. |`app/services/llm_service.py`. | Triggers `_load_generator()`’s exception-handling branch for verification.

def _set_vector_store(monkeypatch, tmp_path, embedding_map):#Defines the vector-ranking and cache test. | Test module. | Verifies ranking, determinism, and normalized-matrix reuse.
    monkeypatch.setattr(vector_store, "CHROMA_DB_PATH", tmp_path)#Begins replacing a vector-store attribute. | pytest monkeypatch fixture. | Resets global vector-store state without changing real modules permanently.
    monkeypatch.setattr(vector_store, "_client", None)#Simulates losing the current cached Chroma client.
    monkeypatch.setattr(vector_store, "_collection", None)#Simulates losing the cached collection reference
    monkeypatch.setattr(#This replaces the single-text embedding function

        embeddings,#Target module.           | Identifies embedding functions.
        "embed_texts",#Function being replaced. | Replaces real batch embedding generation.
        lambda texts: [embedding_map[text] for text in texts],#Defines fake function.Receives a list of texts.embedding_map[text] | Looks up a vector. | Returns a predefined embedding.          | for text in texts   | Iterates over input texts. | Produces one vector per text.

    )
    monkeypatch.setattr(#This replaces the single-text embedding function
        embeddings,#Target module.             | Identifies embedding functions.
        "embed_text",#`embed_text()` handles one text.Why? Vector search needs an embedding for the search question.
        lambda text: embedding_map[text],#Defines fake function.embedding_map[text] | Looks up a vector. | Returns a predefined embedding. 
    )


def test_chroma_search_ranks_cosine_similarity_and_persists(monkeypatch, tmp_path):#Defines vector-search test. | Test file. | Tests Chroma database behavior.| monkeypatch | Pytest fixture. | Replaces embedding and database settings.| tmp_path| Pytest fixture. | Isolates database storage.      
    embedding_map = {#Create fake embeddings
        "first": [1.0, 0.0],#First document direction
        "second": [0.0, 1.0],#Second document direction.
        "question": [0.8, 0.2],#Search-query direction.|Why? Fake vectors make the ranking predictable without generating real ML embeddings.
    }
    _set_vector_store(monkeypatch, tmp_path, embedding_map)#Calls the helper function from Section 8.It resets the test database and replaces embedding functions.
    ids = vector_store.add_chunks(["first", "second"])# ids =| Stores returned identifiers.| Allows us to verify storage. vector_store.add_chunks() | Calls real application function. | Tests inserting chunks into Chroma.| ["first", "second"]| Supplies two text chunks.| Provides test documents.
    results = vector_store.search_vector("question", top_k=2)#`search_vector()` searches the database.* `"question"` is the query.* `top_k=2` requests the two most relevant results.* `results` stores the returned documents and similarity scores.
    assert len(ids) == 2#Verifies that two identifiers were returned.

    assert all(isinstance(vector_id, str) for vector_id in ids)#`all()` checks every element.* `isinstance()` checks an object's type.* `vector_id` represents each ID.* `str` means string.Why? Ensures all returned vector IDs are strings.
    assert [chunk for chunk, _ in results] == ["first", "second"]#list comprehension.* `for chunk, _ in results`: loops through results.* `chunk`: gets the document text.* `_`: ignores the similarity score for this particular assertion.* The resulting list is compared with the expected order.Why? Checks that the first document is ranked ahead of the second.
    assert results[0][1] > results[1][1]#results[0] | First search result.             | [1] | Similarity score in that result.| results[1] | Second search result.            |Why? The first document should have a higher similarity score
    monkeypatch.setattr(vector_store, "_client", None)#Simulates losing the current cached Chroma client.
    monkeypatch.setattr(vector_store, "_collection", None)#Simulates losing the cached collection reference.
    assert vector_store.search_vector("question", top_k=2) == results#Searches again after resetting the cached objects.Why? Checks that the database can be reopened and the previously stored results are still available.

def test_vector_search_rejects_nonpositive_top_k():#Defines test.| Test file.| Checks search input validation.
    with pytest.raises(ValueError,#Expects ValueError.|Pytest.| Confirms invalid values are rejected 
match="top_k"):#Checks error message.| Pytest.| Ensures the message mentions the invalid parameter.
        vector_store.search_vector("question",#Calls actual search function. | vector_store.py.| Tests validation. Search query.                 | Function argument. | Provides a query.                                
top_k=0)#Requests zero results.Function argument.|Tests invalid search configuration.|Why is zero invalid?`top_k` tells the system how many relevant documents to retrieve. Zero means no results, which this implementation is designed to reject.


def test_rag_respects_context_budget_and_reports_usage(monkeypatch):#Defines a test for RAG.* Receives the pytest monkeypatch fixture.* Checks context selection and usage reporting.
    monkeypatch.setattr(#Replace vector search,where
        vector_store,#vector_store| Target
        "search_vector",#Function being replaced. | Avoids real database retrieval.
        lambda query, top_k:#Fake search function.    | Accepts the expected arguments
 [("relevant source", 0.9),#First fake result. | Represents a highly relevant document.
 ("another source", 0.8)],#Second fake result. | Represents another relevant document. Why? We want to test RAG independently of Chroma.

    )
    monkeypatch.setattr(rag, "count_tokens", lambda text: len(text.split()))#Replaces the real token counter.* Splits the text into words.* Counts the words.Why? Makes token counting predictable without a tokenizer model.
    captured = {}#Creates an empty dictionary.Why? Stores the prompt sent to the fake LLM so the test can inspect it later.
    def fake_call(prompt):#Defines fake LLM function.  | Replaces real generation.
        captured["prompt"] = prompt#Saves the generated prompt. | Allows prompt inspection
        return "grounded answer", 12, 3#Fake answer.| Represents LLM output.| 12| Prompt token count.| Simulates input usage.| 3| Completion token count.     | Simulates output usage.   |The function returns a tuple of three values
    monkeypatch.setattr(rag, "call_llm_with_usage", fake_call)#Prevents real model generation while testing the actual RAG orchestration.
    monkeypatch.setattr(rag, "RAG_MAX_INPUT_TOKENS", 26)#Replaces the maximum input token budget with 26.Why? Creates a controlled budget for the test.
    result = rag.query_documents("what is relevant?")#Calls the real RAG function.* Supplies a question.* Stores the response in `result`.
    assert "relevant source" in captured["prompt"]#Verifies that the retrieved relevant source is included in the LLM prompt.
    assert result["answer"] == "grounded answer"#Checks that RAG returns the fake LLM answer.
    assert result["retrieved_chunks"] == 1#Checks that only one chunk was included in the final context.
    assert result["sources"] == ["relevant source"]#Checks that the returned source list contains only the selected document.
    assert result["prompt_tokens"] == 12#Checks that prompt usage is reported correctly.
    assert result["completion_tokens"] == 3#Checks that generated-output usage is reported correctly.


def test_direct_mode_skips_retrieval(monkeypatch):#Defines a test to ensure direct mode bypasses document retrieval.

    monkeypatch.setattr(#Replaces an attribute temporarily.| Pytest.| Prevents real model loading.                 
        vector_store,#Target module. | Identifies retrieval component.
        "search_vector",#Function replaced.| Controls the search result.
        lambda *args, **kwargs:#Fake search function. | Accepts search arguments pytest.fail("direct mode must not retrieve"),
    )
    monkeypatch.setattr(#Replaces actual LLM generation with a fake response.
        rag,
        "call_llm_with_usage",
        lambda prompt: ("direct answer", 8, 2),#Returns:Answer: `direct answer` Prompt tokens: `8`,Completion tokens: `2`

    )#Replaces actual LLM generation with a fake response.



    result = rag.query_documents("general question", mode="direct")#Calls the actual RAG function with direct mode enabled.

    assert result["answer"] == "direct answer"#Correct direct answer. | Confirms generation works.
    assert result["sources"] == []#Empty source list.| No documents were retrieved.
    assert result["retrieved_chunks"] == 0#Zero.| Confirms retrieval was skipped.


def test_rag_rejects_irrelevant_retrieval(monkeypatch):#Defines a test for irrelevant search results.
    monkeypatch.setattr(vector_store, "search_vector", lambda *args, **kwargs: [("noise", -0.5)])#Replaces vector search.Avoids a real database, "noise"|Irrelevant document.|Simulates unrelated content.|-0.5| Negative similarity score.|Represents a poor match in this test's scoring setup.

    monkeypatch.setattr(rag, "RAG_MIN_SIMILARITY", 0)#Temporarily sets the minimum similarity threshold to zero.Why? A score of `-0.5` is below zero, so it should be rejected.

    with pytest.raises(rag.NoDocumentsError, match="relevant enough"):#Expects an exception.| Checks error handling. Expected custom exception. | Indicates no suitable documents were found. | Checks the error message.  | Confirms the correct failure explanation.
        rag.query_documents("question")#Calls actual RAG function. | Exercises retrieval filtering.Supplies user question.    | Starts the retrieval process. 
