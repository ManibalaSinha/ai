#!/usr/bin/env python3
"""Measure local Chroma retrieval latency, token volume, and known-answer recall."""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path


WORKLOADS = (
    (
        "medical",
        "What are the recommended steps for treating seasonal allergic rhinitis?",
        "Seasonal allergic rhinitis",
    ),
    (
        "finance",
        "How should a company calculate its quarterly operating cash flow?",
        "Quarterly operating cash flow",
    ),
    (
        "engineering",
        "What are the steps to rotate application encryption keys safely?",
        "Application encryption key rotation",
    ),
)


def build_documents(size: int) -> tuple[list[str], list[int]]:
    documents = []
    expected_indexes = []
    for topic, _, marker in WORKLOADS:
        expected_indexes.append(len(documents))
        documents.append(
            f"{marker}. The procedure includes planning, validation, execution, "
            f"monitoring, and recording the outcome for the {topic} team."
        )
    while len(documents) < size:
        index = len(documents)
        documents.append(
            f"Unrelated reference note {index}: general operational guidance about "
            "staff scheduling, office inventory, and routine status reporting."
        )
    return documents, expected_indexes


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]


def run(sizes: list[int], top_k: int) -> list[dict]:
    from app.services import embeddings, vector_store
    from app.services.llm_service import count_tokens

    reports = []
    with tempfile.TemporaryDirectory(prefix="ai-api-rag-benchmark-") as temp_dir:
        for size in sizes:
            vector_store.CHROMA_DB_PATH = Path(temp_dir) / str(size)
            vector_store._client = None
            vector_store._collection = None
            documents, expected_indexes = build_documents(size)
            started = time.perf_counter()
            vector_store.add_chunks(documents)
            indexing_seconds = time.perf_counter() - started

            latencies_ms = []
            hits = 0
            retrieved_token_counts = []
            for (_, query, _), expected_index in zip(WORKLOADS, expected_indexes):
                started = time.perf_counter()
                results = vector_store.search_vector(query, top_k=top_k)
                latencies_ms.append((time.perf_counter() - started) * 1000)
                hits += int(documents[expected_index] in [chunk for chunk, _ in results])
                retrieved_token_counts.append(
                    sum(count_tokens(chunk) for chunk, _ in results)
                )

            reports.append(
                {
                    "documents": size,
                    "queries": len(WORKLOADS),
                    "top_k": top_k,
                    "indexing_seconds": round(indexing_seconds, 3),
                    "recall_at_k": round(hits / len(WORKLOADS), 3),
                    "median_query_latency_ms": round(statistics.median(latencies_ms), 2),
                    "p95_query_latency_ms": round(percentile95(latencies_ms), 2),
                    "mean_retrieved_tokens": round(statistics.mean(retrieved_token_counts), 1),
                }
            )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 1000])
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k <= 0 or any(size < len(WORKLOADS) for size in args.sizes):
        parser.error("--top-k must be positive and each corpus must fit all workloads")
    print(json.dumps(run(args.sizes, args.top_k), indent=2))


if __name__ == "__main__":
    main()
