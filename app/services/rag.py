#implements the application’s Retrieval-Augmented Generation logic. It supports direct model answers and document-grounded answers, searches relevant document chunks, respects the configured token budget, and returns answer metadata.

from typing import TypedDict#Imports `TypedDict`, which defines structured dictionary types.Where:** Used for `QueryResult`.*Why:** It specifies the expected keys and value types returned by `query_documents()`.
from app.services import vector_store#Imports the vector-store module.*Where:** Used inside `query_documents()`.Why:** It provides document similarity search through `search_vector()`.
from app.services.llm_service import (#Starts importing several functions and exceptions from the local LLM service.Where:** Used by `query_documents()` and `rag_pipeline()`.Why:** The RAG service needs prompt validation, token counting, answer generation, and usage information.
    PromptTooLongError,#Imports the custom exception for prompts beyond the allowed size.Where:** Used when no retrieved chunk can fit the token budget.*Why:** It gives callers a specific error for oversized prompts.
    call_llm_with_usage,#**What:** Imports the answer-generation function that returns token usage.Where:** Used in both direct and RAG query modes.Why:** The API needs the answer and prompt/completion token counts.
    count_tokens,#Imports the model-aware token-counting function.Where:** Used while selecting document chunks.Why:** It ensures the generated prompt remains within the configured input budget.
)
from app.utils.config import RAG_MAX_INPUT_TOKENS, RAG_MIN_SIMILARITY, RAG_TOP_K#Imports RAG configuration values.Where:** Used throughout `query_documents()`.Why:** They control the maximum prompt size, minimum similarity, and number of searched chunks.

class QueryResult(TypedDict):#Defines the structured dictionary returned by RAG queries.Where:** Used as the return type of `query_documents()`.Why:** It documents and validates the shape of query results at the type level.
    answer: str#Defines the generated answer field.Where:** Inside `QueryResult`.Why:** It declares that the answer must be a string.
    sources: list[str]#Defines the source chunk field.*Where:** Inside `QueryResult`.Why:** It declares that RAG sources must be a list of document text strings.
    prompt_tokens: int#Defines the prompt-token usage field.Where:** Inside `QueryResult`.Why:** It records how many model tokens were used for the prompt.
    completion_tokens: int#Defines the completion-token usage field.Where:** Inside `QueryResult`.Why:** It records how many model tokens were generated in the answer.
    retrieved_chunks: int# Defines the number of retrieved chunks used.Where:** Inside `QueryResult`.Why:** It reports how many document chunks were included in the final prompt


class NoDocumentsError(LookupError):#Defines a custom exception for unavailable or irrelevant document data.Where:** Raised inside `query_documents()`.Why:** It allows API routes to return a specific `404` response.
    pass


def query_documents(query: str, mode: str = "rag") -> QueryResult:#Defines the main RAG query function.Where:** Called by search routes and `rag_pipeline()`.*Why:** It supports direct answers and document-grounded answers and returns usage metadata.
    """Run a direct completion or answer with a token-budgeted retrieved context."""#Documents the function’s behavior.Where:** Inside `query_documents()`.Why:** It explains that the function can bypass retrieval or limit retrieved context by token count.
    instruction = "Answer the question clearly and concisely."#Defines the instruction used for direct answers.Where:** At the beginning of `query_documents()`.Why:** It tells the language model to keep its direct response clear and concise.
    if mode == "direct":#Checks whether the caller selected direct-answer mode.Where:** After defining the instruction.*Why:** Direct mode should call the LLM without searching uploaded documents.
        answer, prompt_tokens, completion_tokens = call_llm_with_usage(#Calls the LLM and captures the answer and token usage.Where:** Inside the direct-mode branch.Why:** It provides direct answer results using the usage-reporting interface.
            f"{instruction}\n\nQuestion:\n{query}"#Builds the direct prompt.Where:** Passed to `call_llm_with_usage()`.Why:** It separates the answer instruction from the submitted question.
        )
        return {#Begins creating the direct-mode result dictionary.Where:** After direct answer generation.Why:** It ensures the result matches the `QueryResult` structure.
            "answer": answer,#Stores the generated answer.*Where:** In the direct-mode result dictionary.Why:** It supplies the answer field.
            "sources": [],#Sets the source list to empty.*Where:** In the direct-mode result dictionary.*Why:** Direct mode does not retrieve or use document sources.
            "prompt_tokens": prompt_tokens,#Stores the direct prompt’s token count.Where:** In the direct-mode result dictionary.Why:** It exposes token usage for monitoring.
            "completion_tokens": completion_tokens,#Stores the generated answer’s token count.Where:** In the direct-mode result dictionary.Why:** It exposes completion usage
            "retrieved_chunks": 0,#Records that no document chunks were retrieved.Where:** In the direct-mode result dictionary.*Why:** Direct mode bypasses vector retrieval.
        }
    if mode != "rag":#Validates that unsupported modes are rejected.*Where:** After the direct-mode branch.*Why:** The only accepted modes are `rag` and `direct`.
        raise ValueError(f"Unsupported query mode: {mode}")#Raises an error containing the invalid mode.Where:** Before vector search begins.Why:** It prevents unexpected behavior from an unsupported mode.
    top_chunks = vector_store.search_vector(query, top_k=RAG_TOP_K)#Searches the vector store for the most relevant document chunks.Where:** In RAG mode.Why:** It retrieves up to `RAG_TOP_K` chunks most similar to the query.
    if not top_chunks:#Checks whether vector search returned any chunks.Where:** Immediately after `search_vector()`.Why:** An empty result means no documents have been uploaded or indexed.
        raise NoDocumentsError("No documents have been uploaded yet")#Raises the no-document exception.Where:** When `top_chunks` is empty.Why:** It produces a clear `404`-level error instead of attempting to build an answer without context.
    top_chunks = [#Begins filtering retrieved chunks by similarity.Where:** After confirming that search returned chunks.Why:** Retrieved documents below the configured threshold should not reach the prompt.
        (chunk, score)#Defines each filtered tuple’s unpacked variables.Where:** In the list comprehension.Why:** It preserves each chunk alongside its similarity score.
        for chunk, score in top_chunks#Iterates over the original retrieved chunk tuples.Where:** Inside the list comprehension.Why:** It examines every retrieved chunk and score.
        if score >= RAG_MIN_SIMILARITY#Keeps only chunks meeting the similarity threshold.
*Where:** In the list-comprehension filter.*Why:** Low-relevance chunks could produce unsupported or misleading answers.
    ]
    if not top_chunks:#Checks whether any chunks passed similarity filtering.Where:** After threshold filtering.Why:** Retrieved documents may exist but still be irrelevant to the query.
        raise NoDocumentsError("No documents were relevant enough to answer this query")#
Raises the no-relevant-document exception.Where:** When no chunk passes `RAG_MIN_SIMILARITY`.Why:** It informs the caller that the available documents cannot support an answer
    base_prompt = (#Begins building the RAG prompt template.Where:** Before chunk-budget selection.Why:** It defines shared instructions and placeholders for document context and the question.
        "Answer the question using only the supplied document context. "#Adds the grounding instruction.Where:** In `base_prompt`.Why:** It prevents the model from inventing information outside the supplied documents.
        "If the context does not contain the answer, say so.\n\n"#Adds the no-answer instruction.Where:** In `base_prompt`.Why:** It makes the model acknowledge insufficient context instead of guessing.
        "Context:\n\nQuestion:\n"#Defines labeled placeholders for context and question.Where:** In `base_prompt`.Why:** It creates a clear structure for the final model prompt.
        f"{query}"#Appends the submitted question.Where:** In `base_prompt`.Why:** It supplies the user’s question to the language model.
    )
    used_chunks = []#Initializes the list of chunks that fit the token budget.Where:** Before iterating over retrieved chunks.Why:** It accumulates only chunks that can be included safely.
    for chunk, _ in top_chunks:#Iterates over relevant chunks while ignoring similarity scores.*Where:** Around token-budget selection.Why:** The ranking is already established, and only chunk text is needed for prompting.
        candidate = "\n\n".join([*used_chunks, chunk])#Builds the text containing all currently selected chunks plus the candidate.Where:** Inside the chunk loop.Why:** It tests whether adding this chunk would fit the prompt budget.
        prompt = base_prompt.replace("Context:\n\n", f"Context:\n{candidate}\n\n")#Creates a candidate prompt containing the document context.Where:** After assembling `candidate`.*Why:** It replaces the context placeholder for token-count validation.
        if count_tokens(prompt) > RAG_MAX_INPUT_TOKENS:#Checks whether the candidate prompt exceeds the input-budget limit.*Where:** After building the candidate prompt.Why:** Oversized prompts should not be sent to the model.
            continue#Skips the current chunk.
Where:** When the candidate prompt exceeds the token limit.*Why:** The chunk loop tries later combinations individually rather than exceeding the model limit.
        used_chunks.append(chunk)#Adds the candidate chunk to the selected context.*Where:** When the candidate prompt fits.Why:** It ensures the chunk is included in the final prompt.

    if not used_chunks:#Checks whether any chunks fit the token budget.Where:** After processing all relevant chunks.Why:** The final prompt cannot be grounded in document context if every chunk is too large.
        raise PromptTooLongError(#Begins raising the oversized-context exception.Where:** When no chunk can fit.*Why:** It explains that the question and retrieved context exceed the model budget.
            "The question and retrieved context exceed the configured model input budget"#Defines the prompt-length error message.Where:** Inside `PromptTooLongError`.Why:** It provides an actionable explanation of why RAG generation cannot proceed.
        )
    context_text = "\n\n".join(used_chunks)#Joins the selected chunks into one context string.*Where:** After chunk selection succeeds.Why:** It creates the document context inserted into the final prompt.
    prompt = base_prompt.replace("Context:\n\n", f"Context:\n{context_text}\n\n")#Creates the final RAG prompt.*Where:** After joining selected chunks.*Why:** It inserts the complete fitted context before the question.
    answer, prompt_tokens, completion_tokens = call_llm_with_usage(prompt)#Generates the final answer and usage counts.Where:** After building the final prompt.Why:** It sends the grounded prompt to the local language model.
    return {#Begins constructing the RAG-mode result dictionary.Where:** After answer generation.Why:** It packages answer, sources, token usage, and retrieval metadata.
        "answer": answer,#Stores the generated RAG answer.Where:** In the RAG result dictionary.Why:** It supplies the answer field.
        "sources": used_chunks,#Stores the document chunks included in the prompt.Where:** In the RAG result dictionary.Why:** It identifies the source context used to generate the answer.
        "prompt_tokens": prompt_tokens,#Stores the final prompt token count.*Where:** In the RAG result dictionary.*Why:** It exposes prompt usage.
        "completion_tokens": completion_tokens,#Stores the completion token count.Where:** In the RAG result dictionary.Why:** It exposes generated answer usage.
        "retrieved_chunks": len(used_chunks),#* Stores the number of chunks actually included.Where:** In the RAG result dictionary.Why:** It differs from raw search count by reporting chunks that fit the prompt budget.
    }


def rag_pipeline(query: str) -> str:#Defines a simplified RAG wrapper.Where:** Used by consumers that need only the answer text.Why:** It hides retrieval result metadata from agent-tool callers.
    """Return only the answer for consumers such as the agent tool."""#Documents the wrapper’s purpose.Where:** Inside `rag_pipeline()`.Why:** It explains that callers receive only answer text.
    return query_documents(query)["answer"]#Runs RAG in the default mode and extracts the answer field.Where:** In `rag_pipeline()`.Why:** It provides a simple string return for agent-tool or other simple consumers
