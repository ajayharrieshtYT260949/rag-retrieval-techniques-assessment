import json
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "task-4-hyde" / "results"

CACHE_PATH = ROOT / "task-1-bm25-vs-vector" / "results" / "embedding_cache.json"
REWRITE_PATH = ROOT / "task-3-query-rewriting" / "results" / "rewriting_results.json"

GENERATE_URL = "http://localhost:11434/api/generate"
EMBED_URL = "http://localhost:11434/api/embeddings"

LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text:latest"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_embedding(text, cache):
    if text not in cache:
        response = requests.post(
            EMBED_URL,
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


def generate_hypothetical_answer(question):
    prompt = f"""
You are assisting a semantic search system for company HR,
IT, finance and workplace policies.

Write ONE short hypothetical answer that could appear in a
company policy document and would help retrieve information
relevant to the user's question.

Rules:
1. Write 2 to 3 concise sentences.
2. Use relevant policy terminology.
3. Do not claim to have read actual company documents.
4. Do not invent policy codes, exact numbers, or unsupported rules.
5. Focus on the likely subject of the question.
6. Return only the hypothetical answer, without headings.

User question: {question}
"""

    response = requests.post(
        GENERATE_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=180
    )
    response.raise_for_status()

    answer = response.json()["response"].strip()

    if not answer:
        raise ValueError("Ollama returned an empty hypothetical answer.")

    return answer


def retrieve(vector, chunks, document_vectors):
    scores = cosine_similarity(vector, document_vectors)
    order = np.argsort(-scores, kind="stable")

    return [chunks[i]["chunk_id"] for i in order]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    chunks = load_json(DATA / "chunks.json")
    questions = load_json(DATA / "vague_questions.json")
    rewriting = load_json(REWRITE_PATH)
    cache = load_json(CACHE_PATH) if CACHE_PATH.exists() else {}

    rewrite_records = {
        record["question_id"]: record
        for record in rewriting["results"]
    }

    document_vectors = np.array(
        [get_embedding(chunk["text"], cache) for chunk in chunks],
        dtype=np.float32
    )

    records = []
    raw_hits = 0
    rewrite_hits = 0
    hyde_hits = 0

    raw_total_latency = 0
    hyde_total_latency = 0
    generation_total_latency = 0
    embedding_total_latency = 0

    print("\nTASK 4: HYDE EVALUATION")
    print("=" * 75)

    for item in questions:
        question = item["question"]
        expected = item["expected_chunk_id"]

        # Original question retrieval
        start = time.perf_counter()
        raw_vector = get_embedding(question, cache)
        raw_ranking = retrieve(raw_vector, chunks, document_vectors)
        raw_latency = time.perf_counter() - start

        raw_hit = expected in raw_ranking[:3]
        raw_hits += int(raw_hit)

        # Query rewriting result from Task 3
        rewrite_record = rewrite_records[item["id"]]
        rewrite_hit = rewrite_record["rewritten_hit"]
        rewrite_hits += int(rewrite_hit)

        # HyDE generation
        hyde_start = time.perf_counter()
        hypothetical_answer = generate_hypothetical_answer(question)
        generation_latency = time.perf_counter() - hyde_start

        # Embed hypothetical answer and retrieve
        embedding_start = time.perf_counter()
        hyde_vector = get_embedding(hypothetical_answer, cache)
        hyde_ranking = retrieve(hyde_vector, chunks, document_vectors)
        embedding_latency = time.perf_counter() - embedding_start

        hyde_latency = generation_latency + embedding_latency
        hyde_hit = expected in hyde_ranking[:3]
        hyde_hits += int(hyde_hit)

        raw_total_latency += raw_latency
        hyde_total_latency += hyde_latency
        generation_total_latency += generation_latency
        embedding_total_latency += embedding_latency

        records.append({
            "question_id": item["id"],
            "question": question,
            "expected_chunk_id": expected,
            "hypothetical_answer": hypothetical_answer,
            "raw_top3": raw_ranking[:3],
            "rewrite_top3": rewrite_record["rewritten_top3"],
            "hyde_top3": hyde_ranking[:3],
            "raw_hit": raw_hit,
            "rewrite_hit": rewrite_hit,
            "hyde_hit": hyde_hit,
            "raw_latency_seconds": raw_latency,
            "hyde_generation_latency_seconds": generation_latency,
            "hyde_embedding_retrieval_latency_seconds": embedding_latency,
            "hyde_total_latency_seconds": hyde_latency
        })

        print(
            f"{item['id']} | Raw: {'YES' if raw_hit else 'NO'} | "
            f"Rewrite: {'YES' if rewrite_hit else 'NO'} | "
            f"HyDE: {'YES' if hyde_hit else 'NO'}"
        )
        print(f"  Question: {question}")
        print(f"  Hypothetical answer: {hypothetical_answer}")

    total = len(questions)

    raw_rate = raw_hits / total
    rewrite_rate = rewrite_hits / total
    hyde_rate = hyde_hits / total

    raw_latency = raw_total_latency / total
    hyde_latency = hyde_total_latency / total

    avg_generation = generation_total_latency / total
    avg_embedding = embedding_total_latency / total

    helps = [
        r for r in records
        if r["hyde_hit"] and not r["raw_hit"]
    ]

    hurts = [
        r for r in records
        if r["raw_hit"] and not r["hyde_hit"]
    ]

    print("\n" + "=" * 75)
    print("STRATEGY COMPARISON")
    print("=" * 75)
    print(f"{'Strategy':<24}{'Hit@3':<12}{'Latency':<16}{'Paid cost'}")
    print("-" * 65)
    print(f"{'Raw question':<24}{raw_rate:<12.2f}{raw_latency:<16.3f}$0.00")
    print(f"{'Query rewriting':<24}{rewrite_rate:<12.2f}"
          f"{rewriting['average_rewrite_latency_seconds']:<16.3f}$0.00")
    print(f"{'HyDE':<24}{hyde_rate:<12.2f}{hyde_latency:<16.3f}$0.00")

    print("\nLATENCY BREAKDOWN")
    print(f"HyDE generation: {avg_generation:.3f} seconds")
    print(f"HyDE embedding + retrieval: {avg_embedding:.3f} seconds")

    print("\nHYDE HELPS")
    if helps:
        for r in helps:
            print(
                f"{r['question_id']} - {r['question']} "
                f"(Expected: {r['expected_chunk_id']})"
            )
    else:
        print("No question improved over raw retrieval in this evaluation.")

    print("\nHYDE HURTS")
    if hurts:
        for r in hurts:
            print(
                f"{r['question_id']} - {r['question']} "
                f"(Expected: {r['expected_chunk_id']})"
            )
    else:
        print("No question regressed compared with raw retrieval.")

    output = {
        "total_questions": total,
        "raw_hit_at_3": raw_rate,
        "rewrite_hit_at_3": rewrite_rate,
        "hyde_hit_at_3": hyde_rate,
        "average_raw_latency_seconds": raw_latency,
        "average_rewrite_latency_seconds":
            rewriting["average_rewrite_latency_seconds"],
        "average_hyde_latency_seconds": hyde_latency,
        "average_hyde_generation_latency_seconds": avg_generation,
        "average_hyde_embedding_retrieval_latency_seconds": avg_embedding,
        "paid_api_cost": 0,
        "helps": [r["question_id"] for r in helps],
        "hurts": [r["question_id"] for r in hurts],
        "results": records
    }

    save_json(RESULTS / "hyde_results.json", output)
    save_json(CACHE_PATH, cache)

    print(f"\nResults saved to: {RESULTS / 'hyde_results.json'}")


if __name__ == "__main__":
    main()
