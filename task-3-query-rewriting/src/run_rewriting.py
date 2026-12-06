import json
import re
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "task-3-query-rewriting" / "results"
CACHE_PATH = ROOT / "task-1-bm25-vs-vector" / "results" / "embedding_cache.json"

OLLAMA_GENERATE = "http://localhost:11434/api/generate"
OLLAMA_EMBED = "http://localhost:11434/api/embeddings"

LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text:latest"
K = 60


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_embedding(text, cache):
    if text not in cache:
        response = requests.post(
            OLLAMA_EMBED,
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=120
        )
        response.raise_for_status()
        cache[text] = response.json()["embedding"]

    return np.array(cache[text], dtype=np.float32)


def cosine_similarity(query, documents):
    denominator = np.linalg.norm(documents, axis=1) * np.linalg.norm(query)
    return np.divide(
        documents @ query,
        denominator,
        out=np.zeros(len(documents), dtype=np.float32),
        where=denominator != 0
    )


def rrf(rankings, k=60):
    scores = {}

    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    return sorted(scores, key=lambda doc: (-scores[doc], doc))


def rewrite_query(question):
    prompt = f"""
You are a query rewriting assistant for company policy document search.

Rewrite the user question into exactly THREE alternative search questions.

Rules:
1. Preserve the original meaning and intent.
2. Expand abbreviations and informal expressions.
3. Make each alternative clear and independently understandable.
4. Use different natural phrasings.
5. Do not invent policy codes, numbers, rules, or facts.
6. Return only valid JSON in this format:
{{"rewrites": ["alternative 1", "alternative 2", "alternative 3"]}}

User question: {question}
"""

    response = requests.post(
        OLLAMA_GENERATE,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0}
        },
        timeout=180
    )
    response.raise_for_status()

    content = response.json()["response"]
    parsed = json.loads(content)
    rewrites = parsed["rewrites"]

    if (
        not isinstance(rewrites, list)
        or len(rewrites) != 3
        or not all(isinstance(x, str) and x.strip() for x in rewrites)
    ):
        raise ValueError(f"Invalid rewrite output: {content}")

    return [x.strip() for x in rewrites]


def retrieve(query, chunks, document_vectors, cache):
    vector = get_embedding(query, cache)
    scores = cosine_similarity(vector, document_vectors)
    order = np.argsort(-scores, kind="stable")
    return [chunks[i]["chunk_id"] for i in order]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    chunks = load_json(DATA / "chunks.json")
    questions = load_json(DATA / "vague_questions.json")
    cache = load_json(CACHE_PATH) if CACHE_PATH.exists() else {}

    document_vectors = np.array(
        [get_embedding(chunk["text"], cache) for chunk in chunks],
        dtype=np.float32
    )

    records = []
    baseline_hits = 0
    rewrite_hits = 0

    total_baseline_latency = 0
    total_rewrite_latency = 0
    total_llm_latency = 0

    print("\nTASK 3: QUERY REWRITING")
    print("=" * 75)

    for item in questions:
        question = item["question"]
        expected = item["expected_chunk_id"]

        # Original query retrieval
        start = time.perf_counter()
        original_ranking = retrieve(
            question, chunks, document_vectors, cache
        )
        baseline_latency = time.perf_counter() - start

        baseline_hit = expected in original_ranking[:3]
        baseline_hits += int(baseline_hit)

        # Generate three alternatives
        rewrite_start = time.perf_counter()
        rewrites = rewrite_query(question)
        llm_latency = time.perf_counter() - rewrite_start

        # Retrieve original + three rewrites
        retrieval_start = time.perf_counter()

        rankings = [original_ranking]

        for rewrite in rewrites:
            rankings.append(
                retrieve(rewrite, chunks, document_vectors, cache)
            )

        fused = rrf(rankings, k=60)
        rewrite_latency = time.perf_counter() - retrieval_start

        rewrite_hit = expected in fused[:3]
        rewrite_hits += int(rewrite_hit)

        total_baseline_latency += baseline_latency
        total_rewrite_latency += llm_latency + rewrite_latency
        total_llm_latency += llm_latency

        records.append({
            "question_id": item["id"],
            "question": question,
            "expected_chunk_id": expected,
            "rewrites": rewrites,
            "baseline_top3": original_ranking[:3],
            "rewritten_top3": fused[:3],
            "baseline_hit": baseline_hit,
            "rewritten_hit": rewrite_hit,
            "baseline_latency_seconds": baseline_latency,
            "rewrite_llm_latency_seconds": llm_latency,
            "rewrite_retrieval_latency_seconds": rewrite_latency
        })

        print(
            f"{item['id']} | "
            f"Original: {'YES' if baseline_hit else 'NO'} | "
            f"Rewritten: {'YES' if rewrite_hit else 'NO'}"
        )
        print(f"  Question: {question}")
        for index, rewrite in enumerate(rewrites, 1):
            print(f"  Rewrite {index}: {rewrite}")

    total = len(questions)

    baseline_rate = baseline_hits / total
    rewrite_rate = rewrite_hits / total

    avg_baseline = total_baseline_latency / total
    avg_rewrite = total_rewrite_latency / total
    avg_llm = total_llm_latency / total
    extra_latency = avg_rewrite - avg_baseline

    output = {
        "total_questions": total,
        "baseline_hit_at_3": baseline_rate,
        "rewritten_hit_at_3": rewrite_rate,
        "baseline_hits": baseline_hits,
        "rewritten_hits": rewrite_hits,
        "average_baseline_latency_seconds": avg_baseline,
        "average_rewrite_latency_seconds": avg_rewrite,
        "average_llm_latency_seconds": avg_llm,
        "average_extra_latency_seconds": extra_latency,
        "paid_api_cost": 0,
        "cost_note": "Local Ollama inference; no paid API usage.",
        "results": records
    }

    save_json(RESULTS / "rewriting_results.json", output)
    save_json(CACHE_PATH, cache)

    print("\n" + "=" * 75)
    print("QUERY REWRITING EVALUATION")
    print("=" * 75)
    print(f"Without rewriting Hit@3: {baseline_hits}/{total} = {baseline_rate:.2f}")
    print(f"With rewriting Hit@3:    {rewrite_hits}/{total} = {rewrite_rate:.2f}")
    print(f"Average baseline latency: {avg_baseline:.3f} seconds")
    print(f"Average rewritten latency: {avg_rewrite:.3f} seconds")
    print(f"Average extra latency: {extra_latency:+.3f} seconds")
    print(f"Average Ollama generation latency: {avg_llm:.3f} seconds")
    print("Paid API cost: $0.00 (local Ollama)")

    print(f"\nResults saved to: {RESULTS / 'rewriting_results.json'}")


if __name__ == "__main__":
    main()
