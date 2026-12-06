import json
import re
import time
from pathlib import Path

import numpy as np
import requests
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "task-1-bm25-vs-vector" / "results"

OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text:latest"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def get_embedding(text):
    response = requests.post(
        OLLAMA_URL,
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=120
    )
    response.raise_for_status()
    return response.json()["embedding"]


def cached_embedding(text, cache):
    if text not in cache:
        cache[text] = get_embedding(text)
        save_cache(cache)
    return np.array(cache[text], dtype=np.float32)


def save_cache(cache):
    cache_path = RESULTS / "embedding_cache.json"
    cache_path.write_text(json.dumps(cache), encoding="utf-8")


def cosine_similarity(query_vector, document_matrix):
    query_norm = np.linalg.norm(query_vector)
    document_norms = np.linalg.norm(document_matrix, axis=1)

    if query_norm == 0:
        raise ValueError("Query embedding has zero magnitude.")

    similarities = document_matrix @ query_vector
    denominators = document_norms * query_norm

    return np.divide(
        similarities,
        denominators,
        out=np.zeros_like(similarities),
        where=denominators != 0
    )


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    chunks = load_json(DATA / "chunks.json")
    questions = load_json(DATA / "evaluation_questions.json")

    cache_path = RESULTS / "embedding_cache.json"
    cache = load_json(cache_path) if cache_path.exists() else {}

    chunk_texts = [chunk["text"] for chunk in chunks]
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    print("Building BM25 index...")
    tokenized_chunks = [tokenize(text) for text in chunk_texts]
    bm25 = BM25Okapi(tokenized_chunks)

    print("Loading document embeddings...")
    document_vectors = np.array(
        [cached_embedding(text, cache) for text in chunk_texts],
        dtype=np.float32
    )

    records = []
    bm25_hits = 0
    vector_hits = 0

    print("\nEvaluating 12 questions...\n")

    for question in questions:
        query = question["question"]
        expected = question["expected_chunk_id"]

        # BM25 retrieval
        bm25_scores = bm25.get_scores(tokenize(query))
        bm25_order = np.argsort(-bm25_scores, kind="stable")[:3]
        bm25_top3 = [chunk_ids[i] for i in bm25_order]

        # Vector retrieval
        query_vector = cached_embedding(query, cache)
        vector_scores = cosine_similarity(query_vector, document_vectors)
        vector_order = np.argsort(-vector_scores, kind="stable")[:3]
        vector_top3 = [chunk_ids[i] for i in vector_order]

        bm25_hit = expected in bm25_top3
        vector_hit = expected in vector_top3

        bm25_hits += int(bm25_hit)
        vector_hits += int(vector_hit)

        records.append({
            "question_id": question["id"],
            "type": question["type"],
            "question": query,
            "expected_chunk_id": expected,
            "bm25_top3": bm25_top3,
            "vector_top3": vector_top3,
            "bm25_hit": bm25_hit,
            "vector_hit": vector_hit
        })

        print(
            f"{question['id']} | "
            f"BM25: {'YES' if bm25_hit else 'NO'} | "
            f"Vector: {'YES' if vector_hit else 'NO'}"
        )

    total = len(questions)
    bm25_rate = bm25_hits / total
    vector_rate = vector_hits / total

    exact = [r for r in records if r["type"] == "exact"]
    semantic = [r for r in records if r["type"] == "semantic"]

    print("\n" + "=" * 76)
    print("TASK 1: BM25 VS VECTOR SEARCH")
    print("=" * 76)

    print(
        f"{'Question':<65} | {'BM25':<8} | {'Vector':<8}"
    )
    print("-" * 90)

    for r in records:
        print(
            f"{r['question'][:65]:<65} | "
            f"{'YES' if r['bm25_hit'] else 'NO':<8} | "
            f"{'YES' if r['vector_hit'] else 'NO':<8}"
        )

    print("-" * 90)
    print(f"BM25 Hit@3:   {bm25_hits}/{total} = {bm25_rate:.2f}")
    print(f"Vector Hit@3: {vector_hits}/{total} = {vector_rate:.2f}")

    exact_bm25 = sum(r["bm25_hit"] for r in exact)
    exact_vector = sum(r["vector_hit"] for r in exact)
    semantic_bm25 = sum(r["bm25_hit"] for r in semantic)
    semantic_vector = sum(r["vector_hit"] for r in semantic)

    print("\nFOUR-LINE ANALYSIS")
    print("1. BM25 is useful for exact policy codes, names and numerical terms.")
    print("2. Vector search identifies related meaning even when wording differs.")
    print("3. BM25 can struggle with paraphrases and vocabulary mismatches.")
    print("4. Vector search can miss exact identifiers or precise numerical references.")

    print("\nBREAKDOWN")
    print(f"Exact questions  - BM25: {exact_bm25}/6 | Vector: {exact_vector}/6")
    print(f"Semantic questions - BM25: {semantic_bm25}/6 | Vector: {semantic_vector}/6")

    output = {
        "total_questions": total,
        "bm25_hit_at_3": bm25_rate,
        "vector_hit_at_3": vector_rate,
        "bm25_hits": bm25_hits,
        "vector_hits": vector_hits,
        "exact_bm25_hits": exact_bm25,
        "exact_vector_hits": exact_vector,
        "semantic_bm25_hits": semantic_bm25,
        "semantic_vector_hits": semantic_vector,
        "results": records
    }

    (RESULTS / "comparison_results.json").write_text(
        json.dumps(output, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {RESULTS}")
    print("Embedding cache saved for reuse.")


if __name__ == "__main__":
    main()
