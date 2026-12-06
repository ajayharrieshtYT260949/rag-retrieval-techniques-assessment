import json
import re
from pathlib import Path

import numpy as np
import requests
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "task-2-hybrid-search" / "results"
CACHE_PATH = ROOT / "task-1-bm25-vs-vector" / "results" / "embedding_cache.json"

OLLAMA_URL = "http://localhost:11434/api/embeddings"
MODEL = "nomic-embed-text:latest"
K = 60
WEIGHTS = [0.3, 0.5, 0.7]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def get_embedding(text, cache):
    if text not in cache:
        response = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": text},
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


def rrf(rankings, k=60, weights=None):
    """Fuse ranked document-ID lists using weighted reciprocal ranks."""
    if not rankings:
        return []

    if weights is None:
        weights = [1.0 / len(rankings)] * len(rankings)

    if len(weights) != len(rankings):
        raise ValueError("Each ranking must have one corresponding weight.")

    if not np.isclose(sum(weights), 1.0):
        raise ValueError("Weights must sum to 1.")

    scores = {}

    for ranking, weight in zip(rankings, weights):
        for rank, document_id in enumerate(ranking, start=1):
            scores[document_id] = (
                scores.get(document_id, 0.0)
                + weight / (k + rank)
            )

    return sorted(scores, key=lambda doc: (-scores[doc], doc))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    chunks = load_json(DATA / "chunks.json")
    questions = load_json(DATA / "evaluation_questions.json")
    cache = load_json(CACHE_PATH) if CACHE_PATH.exists() else {}

    ids = [chunk["chunk_id"] for chunk in chunks]
    texts = [chunk["text"] for chunk in chunks]

    bm25 = BM25Okapi([tokenize(text) for text in texts])

    document_vectors = np.array(
        [get_embedding(text, cache) for text in texts],
        dtype=np.float32
    )

    weight_results = {
        weight: {"hits": 0, "questions": []}
        for weight in WEIGHTS
    }

    bm25_hits = 0
    vector_hits = 0
    records = []

    for question in questions:
        query = question["question"]
        expected = question["expected_chunk_id"]

        bm25_scores = bm25.get_scores(tokenize(query))
        bm25_order = np.argsort(-bm25_scores, kind="stable")
        bm25_ranking = [ids[i] for i in bm25_order]

        query_vector = get_embedding(query, cache)
        vector_scores = cosine_similarity(query_vector, document_vectors)
        vector_order = np.argsort(-vector_scores, kind="stable")
        vector_ranking = [ids[i] for i in vector_order]

        bm25_top3 = bm25_ranking[:3]
        vector_top3 = vector_ranking[:3]

        bm25_hit = expected in bm25_top3
        vector_hit = expected in vector_top3

        bm25_hits += int(bm25_hit)
        vector_hits += int(vector_hit)

        record = {
            "question_id": question["id"],
            "question": query,
            "expected_chunk_id": expected,
            "bm25_hit": bm25_hit,
            "vector_hit": vector_hit,
            "hybrid": {}
        }

        for weight in WEIGHTS:
            fused = rrf(
                [bm25_ranking, vector_ranking],
                k=K,
                weights=[weight, 1 - weight]
            )

            hit = expected in fused[:3]
            weight_results[weight]["hits"] += int(hit)

            record["hybrid"][str(weight)] = {
                "hit": hit,
                "top3": fused[:3]
            }

        records.append(record)

    total = len(questions)

    print("\n" + "=" * 75)
    print("TASK 2: HYBRID SEARCH WITH WEIGHTED RRF")
    print("=" * 75)

    print(f"BM25 Hit@3:   {bm25_hits}/{total} = {bm25_hits / total:.2f}")
    print(f"Vector Hit@3: {vector_hits}/{total} = {vector_hits / total:.2f}")

    print("\nWEIGHT COMPARISON")
    print(f"{'BM25 Weight':<18}{'Vector Weight':<18}{'Hits':<12}{'Hit@3'}")
    print("-" * 60)

    summary = {}

    for weight in WEIGHTS:
        hits = weight_results[weight]["hits"]
        rate = hits / total

        summary[str(weight)] = {
            "bm25_weight": weight,
            "vector_weight": 1 - weight,
            "hits": hits,
            "hit_at_3": rate
        }

        print(
            f"{weight:<18.1f}{1-weight:<18.1f}"
            f"{hits}/{total:<9}{rate:.2f}"
        )

    best_weight = max(
        WEIGHTS,
        key=lambda w: (
            weight_results[w]["hits"],
            -abs(w - 0.5)
        )
    )

    print("\nDEFAULT WEIGHT SELECTION")
    print(f"Selected BM25 weight: {best_weight}")
    print(f"Selected Vector weight: {1-best_weight}")
    print(
        f"Selected Hybrid Hit@3: "
        f"{weight_results[best_weight]['hits']}/{total} "
        f"= {weight_results[best_weight]['hits']/total:.2f}"
    )

    output = {
        "k": K,
        "weights": summary,
        "selected_default_bm25_weight": best_weight,
        "bm25_hit_at_3": bm25_hits / total,
        "vector_hit_at_3": vector_hits / total,
        "results": records
    }

    (RESULTS / "hybrid_results.json").write_text(
        json.dumps(output, indent=2),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {RESULTS / 'hybrid_results.json'}")


if __name__ == "__main__":
    main()
