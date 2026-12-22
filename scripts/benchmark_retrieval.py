#is a local performance harness for the application’s Chroma RAG retrieval implementation.
"""Measure local Chroma retrieval latency, token volume, and known-answer recall."""

import argparse# Imports command-line argument support. Where: Module imports. Why: Parses --sizes and --top-k.
import json# Imports JSON serialization. Where: Module imports. Why: Prints benchmark reports in structured JSON.
import statistics# Imports statistical functions. Where: Module imports. Why: Calculates median query latency.
import tempfile#Imports temporary-directory support. Where: Module imports. Why: Keeps benchmark data isolated from the real Chroma database.
import time#Imports time functions. Where: Module imports. Why: Measures indexing and query duration.
from pathlib import Path#Imports Path. Where: Module imports. Why: Builds platform-safe temporary database paths.


WORKLOADS = (#Imports Path. Where: Module imports. Why: Builds platform-safe temporary database paths.
    (
        "medical",#Names the workload. Where: First value of the medical tuple. Why: Identifies this workload’s topic.
        "What are the recommended steps for treating seasonal allergic rhinitis?",#Defines the medical query. Where: Second value of the tuple. Why: Tests semantic retrieval with a representative question.
        "Seasonal allergic rhinitis",#Defines the expected document marker. Where: Third value of the tuple. Why: Lets the script recognize the correct retrieved document.
    ),
    (#Begins the finance workload tuple. Where: Inside WORKLOADS. Why: Groups the finance values.
        "finance",#Names the finance workload. Where: Inside WORKLOADS. Why: Identifies the topic.
        "How should a company calculate its quarterly operating cash flow?",# Defines the finance query. Where: Inside WORKLOADS. Why: Tests retrieval for an operating-cash-flow question.
        "Quarterly operating cash flow",#Defines the expected finance marker. Where: Inside WORKLOADS. Why: Identifies the known correct document.
    ),
    (
        "engineering",#Names the engineering workload. Where: Inside WORKLOADS. Why: Identifies the topic.
        "What are the steps to rotate application encryption keys safely?",#Defines the encryption-key query. Where: Inside WORKLOADS. Why: Tests semantic retrieval for engineering content.
        "Application encryption key rotation",#Defines the expected engineering marker. Where: Inside WORKLOADS. Why: Identifies the known correct document.
    ),
)


def build_documents(size: int) -> tuple[list[str], list[int]]:# Defines a synthetic corpus builder. Where: Module scope. Why: Creates documents and records each known-answer document’s index.
    documents = []#Initializes the document list. Where: Inside build_documents. Why: Collects generated documents.
    expected_indexes = []#Initializes the expected-index list. Where: Inside build_documents. Why: Records where each known-answer document is inserted.
    for topic, _, marker in WORKLOADS:# Iterates over workload topics and markers. Where: Inside build_documents. Why: Creates one known-answer document per workload.
        expected_indexes.append(len(documents))#Stores the next document’s index. Where: Inside the workload loop. Why: Enables recall validation after retrieval.
        documents.append(# Begins inserting a known-answer document. Where: Inside the workload loop. Why: Adds one topic-specific record to the corpus.
            f"{marker}. The procedure includes planning, validation, execution, "#Creates the first line of the document text. Where: Inside documents.append. Why: Gives the document a recognizable marker and procedure words.
            f"monitoring, and recording the outcome for the {topic} team."#Completes the document text. Where: Inside documents.append. Why: Adds enough natural-language context for semantic embedding.
        )
    while len(documents) < size:#Starts padding the corpus. Where: Inside build_documents. Why: Reaches the requested corpus size with irrelevant documents.
        index = len(documents)#Records a unique padding-document number. Where: Inside the padding loop. Why: Distinguishes each unrelated document.
        documents.append(#Begins constructing a padding document. Where: Inside the padding loop. Why: Adds distractor content to the corpus.
            f"Unrelated reference note {index}: general operational guidance about "#Starts distractor text with a unique index. Where: Inside documents.append. Why: Adds irrelevant, distinguishable content.
            "staff scheduling, office inventory, and routine status reporting."# Completes distractor text. Where: Inside documents.append. Why: Keeps padding text on unrelated operational topics.
        )
    return documents, expected_indexes#Returns the corpus and answer locations. Where: End of build_documents. Why: Supplies both retrieval input and recall expectations.


def percentile95(values: list[float]) -> float:#Defines a percentile calculator. Where: Module scope. Why: Computes a p95-style latency value without external dependencies.
    ordered = sorted(values)#Sorts latency values ascending. Where: Inside percentile95. Why: Arranges values for percentile lookup.
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]#Selects a capped 95th-percentile index. Where: End of percentile95. Why: Produces p95 while remaining safe for empty or short result sets.


def run(sizes: list[int], top_k: int) -> list[dict]:#Defines the benchmark runner. Where: Module scope. Why: Executes corpus indexing and retrieval measurements.
    from app.services import embeddings, vector_store#Imports application retrieval services locally. Where: Inside run. Why: Avoids importing heavyweight model code until benchmarking starts.
    from app.services.llm_service import count_tokens#Imports the application tokenizer wrapper. Where: Inside run. Why: Counts retrieved context using the answer-model tokenizer.

    reports = []# Initializes benchmark results. Where: Inside run. Why: Collects one report per corpus size.
    with tempfile.TemporaryDirectory(prefix="ai-api-rag-benchmark-") as temp_dir:#Creates and manages a temporary directory. Where: Inside run. Why: Removes all benchmark Chroma data after execution.
        for size in sizes:#Iterates through requested corpus sizes. Where: Inside the temporary directory block. Why: Benchmarks each size independently.
            vector_store.CHROMA_DB_PATH = Path(temp_dir) / str(size)#Reconfigures Chroma’s database path. Where: Inside the size loop. Why: Gives each corpus a separate temporary database.
            vector_store._client = None#Clears Chroma’s cached client. Where: Inside the size loop. Why: Forces creation of a client for the new database path.
            vector_store._collection = None#Clears Chroma’s cached collection. Where: Inside the size loop. Why: Prevents reuse of a collection from the previous corpus.
            documents, expected_indexes = build_documents(size)#Generates the synthetic corpus. Where: Inside the size loop. Why: Provides documents and known-answer locations for the benchmark.
            started = time.perf_counter()#Starts indexing timing. Where: Inside the size loop. Why: Captures high-resolution start time.
            vector_store.add_chunks(documents)#Embeds and inserts every document. Where: Inside the size loop. Why: Measures real application ingestion through Chroma.
            indexing_seconds = time.perf_counter() - started#Computes indexing duration. Where: Inside the size loop. Why: Records total corpus indexing time.

            latencies_ms = []#Initializes query-latency measurements. Where: Per corpus size. Why: Stores latency for later median and p95 calculations.
            hits = 0#Initializes recall hits. Where: Per corpus size. Why: Counts workloads whose known-answer document appears in results.
            retrieved_token_counts = []# Initializes context-token measurements. Where: Per corpus size. Why: Stores retrieved token counts across workloads.
            for (_, query, _), expected_index in zip(WORKLOADS, expected_indexes):#Iterates through workloads and answer indexes. Where: Per corpus size. Why: Runs one query against each known-answer document.
                started = time.perf_counter()#Starts query timing. Where: Inside the query loop. Why: Measures from just before retrieval begins.
                results = vector_store.search_vector(query, top_k=top_k)#Runs semantic vector search. Where: Inside the query loop. Why: Exercises the production retrieval function with the configured top-K.
                latencies_ms.append((time.perf_counter() - started) * 1000)# Converts elapsed query time to milliseconds. Where: Inside the query loop. Why: Records latency, including query embedding and Chroma search.
                hits += int(documents[expected_index] in [chunk for chunk, _ in results])#Checks exact recall. Where: Inside the query loop. Why: Adds one hit when the known-answer document is among the returned chunks.
                retrieved_token_counts.append(#Starts computing retrieved-context token count. Where: Inside the query loop. Why: Measures how much context this workload retrieves
                    sum(count_tokens(chunk) for chunk, _ in results)#Counts tokens in every returned chunk. Where: Inside the token-count append. Why: Produces a model-token-based context size.
                )

            reports.append(#Starts building the corpus report. Where: Per corpus size. Why: Records aggregated metrics for this size.
                {
                    "documents": size,#Stores the corpus size. Where: Report dictionary. Why: Labels benchmark results by document count.
                    "queries": len(WORKLOADS),#Stores the query count. Where: Report dictionary. Why: Reports how many recall workloads were run.
                    "top_k": top_k,# Stores the requested search-result count.Where:** In the report dictionary.*Why:** It identifies the retrieval configuration used.
                    "indexing_seconds": round(indexing_seconds, 3),#Stores indexing duration rounded to three decimal places.Where:** In the report dictionary.Why:** It makes the output concise and readable.
                    "recall_at_k": round(hits / len(WORKLOADS), 3),#Calculates and stores recall.Where:** In the report dictionary.Why:** It reports the fraction of known-answer documents successfully retrieved.
 "median_query_latency_ms": round(statistics.median(latencies_ms), 2),#Calculates median query latency.Where:** In the report dictionary.Why:** It summarizes central latency behavior across the workloads
                    "p95_query_latency_ms": round(percentile95(latencies_ms), 2),#**What:** Calculates and stores the benchmark’s p95-style latency.*Where:** In the report dictionary.Why:** It shows the slower end of retrieval latency.
                    "mean_retrieved_tokens": round(statistics.mean(retrieved_token_counts), 1),#Calculates mean token volume of retrieved contexts.Where:** In the report dictionary.Why:** It shows how much text is typically retrieved per query.
                }
            )
    return reports#Returns all corpus benchmark reports.Where:** After the temporary-directory block.Why:** `main()` receives the complete benchmark results.

def main():#Defines the command-line entry function.Where:** At module scope.Why:** It parses arguments and starts the benchmark.
    parser = argparse.ArgumentParser(description=__doc__)#
Creates an argument parser using the module docstring.Where:** Inside `main()`.*Why:** It provides help text describing the benchmark.
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 1000])#Adds a multi-value corpus-size option.Where:** In the argument parser.Why:** It lets users benchmark custom corpus sizes and defaults to 100 and 1000 documents.
    parser.add_argument("--top-k", type=int, default=5)# Adds the retrieval-result count option.Where:** In the argument parser.*Why:** It defaults to five retrieved chunks but permits custom values.
    args = parser.parse_args()#Parses command-line arguments.Where:** After registering arguments.Why:** It converts user input into `args.sizes` and `args.top_k`.
    if args.top_k <= 0 or any(size < len(WORKLOADS) for size in args.sizes):#Validates `top-k` and corpus sizes.Where:** Immediately after parsing arguments.Why:** Every workload needs a document in the corpus, and `top-k` must be positive.
        parser.error("--top-k must be positive and each corpus must fit all workloads")#Stops execution with a usage error.Where:** Inside argument validation.Why:** It explains that invalid benchmark arguments were supplied.
    print(json.dumps(run(args.sizes, args.top_k), indent=2))#Runs the benchmark and prints formatted JSON.Where:** At the end of `main()`.Why:** It provides machine-readable benchmark output.

if __name__ == "__main__":#Checks whether the file is executed directly.Where:** At module scope.Why:** It prevents `main()` from running when the module is only imported.
    main()#Calls the benchmark entry function.Where:** Inside the direct-execution guard.
Why:** It starts argument parsing and benchmark execution.