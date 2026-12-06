import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative_path):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


task1 = load_module(
    "task1",
    "task-1-bm25-vs-vector/src/run_comparison.py"
)

task2 = load_module(
    "task2",
    "task-2-hybrid-search/src/run_hybrid.py"
)

task3 = load_module(
    "task3",
    "task-3-query-rewriting/src/run_rewriting.py"
)

task4 = load_module(
    "task4",
    "task-4-hyde/src/run_hyde.py"
)


def test_task1_tokenize_normalizes_text():
    assert task1.tokenize("WFH Rules? Policy-014!") == [
        "wfh", "rules", "policy", "014"
    ]


def test_task1_cosine_similarity():
    query = np.array([1.0, 0.0], dtype=np.float32)
    documents = np.array(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
        dtype=np.float32
    )

    scores = task1.cosine_similarity(query, documents)

    assert np.allclose(scores, [1.0, 0.0, -1.0])


def test_task1_cosine_rejects_zero_query():
    query = np.array([0.0, 0.0], dtype=np.float32)
    documents = np.array([[1.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError):
        task1.cosine_similarity(query, documents)


def test_task2_rrf_combines_rankings():
    result = task2.rrf(
        [["A", "B"], ["B", "C"]],
        k=60,
        weights=[0.5, 0.5]
    )

    assert result[0] == "B"
    assert set(result) == {"A", "B", "C"}


def test_task2_rrf_rejects_mismatched_weights():
    with pytest.raises(ValueError):
        task2.rrf(
            [["A"], ["B"]],
            weights=[1.0]
        )


def test_task2_rrf_rejects_weights_not_summing_to_one():
    with pytest.raises(ValueError):
        task2.rrf(
            [["A"], ["B"]],
            weights=[0.3, 0.3]
        )


def test_task2_rrf_handles_empty_rankings():
    assert task2.rrf([]) == []


def test_task3_rrf_combines_multiple_rankings():
    result = task3.rrf(
        [["A", "B"], ["B", "C"]],
        k=60
    )

    assert result[0] == "B"
    assert set(result) == {"A", "B", "C"}


def test_task4_cosine_similarity():
    query = np.array([1.0, 0.0], dtype=np.float32)
    documents = np.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=np.float32
    )

    scores = task4.cosine_similarity(query, documents)

    assert np.allclose(scores, [1.0, 0.0])


def test_task4_retrieve_returns_ranked_chunk_ids():
    chunks = [
        {"chunk_id": "A"},
        {"chunk_id": "B"},
        {"chunk_id": "C"}
    ]

    document_vectors = np.array(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
        dtype=np.float32
    )

    query_vector = np.array([1.0, 0.0], dtype=np.float32)

    result = task4.retrieve(
        query_vector,
        chunks,
        document_vectors
    )

    assert result == ["A", "B", "C"]


def test_saved_benchmark_results_are_consistent():
    task1_result = json.loads(
        (ROOT / "task-1-bm25-vs-vector/results/comparison_results.json")
        .read_text(encoding="utf-8")
    )

    task2_result = json.loads(
        (ROOT / "task-2-hybrid-search/results/hybrid_results.json")
        .read_text(encoding="utf-8")
    )

    task3_result = json.loads(
        (ROOT / "task-3-query-rewriting/results/rewriting_results.json")
        .read_text(encoding="utf-8")
    )

    task4_result = json.loads(
        (ROOT / "task-4-hyde/results/hyde_results.json")
        .read_text(encoding="utf-8")
    )

    assert task1_result["total_questions"] == 12
    assert task1_result["bm25_hits"] == 11
    assert task1_result["vector_hits"] == 12

    assert task2_result["selected_default_bm25_weight"] == 0.5
    assert task2_result["weights"]["0.5"]["hits"] == 12

    assert task3_result["total_questions"] == 10
    assert task3_result["baseline_hits"] == 9
    assert task3_result["rewritten_hits"] == 10

    assert task4_result["total_questions"] == 10
    assert task4_result["raw_hit_at_3"] == 0.9
    assert task4_result["hyde_hit_at_3"] == 1.0
    assert task4_result["helps"] == ["V01"]
    assert task4_result["hurts"] == []
