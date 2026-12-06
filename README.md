# RAG Retrieval Techniques Assessment

A hands-on Python assessment comparing four retrieval techniques used in Retrieval-Augmented Generation (RAG) systems:

1. BM25 vs. Vector Search
2. Hybrid Search using Reciprocal Rank Fusion (RRF)
3. Query Rewriting
4. Hypothetical Document Embeddings (HyDE)

The project uses a shared company-policy dataset and locally hosted Ollama models to evaluate retrieval quality, latency, and trade-offs without paid API services.

---

## Project Objectives

- Understand lexical and semantic retrieval.
- Compare BM25 and dense vector retrieval.
- Combine different retrieval rankings using weighted Reciprocal Rank Fusion.
- Improve vague queries through LLM-based query rewriting.
- Evaluate HyDE using generated hypothetical answers.
- Measure Hit@3 and observed local inference latency.
- Understand accuracy, latency, and reliability trade-offs in RAG systems.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Lexical retrieval | rank-bm25 |
| Numerical operations | NumPy |
| Embeddings | Ollama nomic-embed-text |
| Local LLM | Ollama qwen2.5:1.5b |
| HTTP requests | Requests |
| Testing | Pytest |
| Data format | JSON |

All LLM generation and embedding operations run locally through Ollama.

No paid API key, cloud inference service, or Docker is required.

## Architecture

```text
                    Shared Dataset
                          |
             +------------+------------+
             |                         |
         12 Policy Chunks       Evaluation Questions
             |                         |
             +------------+------------+
                          |
                Retrieval Experiments
                          |
       +------------------+------------------+
       |                  |                  |
    Task 1             Task 2             Task 3
  BM25 vs Vector     Hybrid Search     Query Rewriting
       |                  |                  |
       +------------------+------------------+
                          |
                        Task 4
                         HyDE
                          |
                  Evaluation Results
                          |
                JSON Reports + Analysis
```

## Dataset

A common dataset is used across the experiments to maintain consistency.

| Dataset | Records |
|---|---:|
| Policy chunks | 12 |
| Task 1 evaluation questions | 12 |
| Exact-term questions | 6 |
| Semantic questions | 6 |
| Vague questions | 10 |

Each evaluation question includes an expected chunk ID used as the ground truth.

## Task 1 — BM25 vs. Vector Search

### BM25

BM25 is a lexical retrieval algorithm that ranks documents using term frequency, inverse document frequency, and document-length normalization.

It is useful when queries contain exact terms, identifiers, policy codes, or specific vocabulary.

### Vector Search

Vector search represents queries and documents as numerical embeddings.

This experiment uses `nomic-embed-text` to generate 768-dimensional embeddings and NumPy cosine similarity to rank documents.

Cosine similarity measures the angle-based similarity between two vectors.

### Results

| Retrieval method | Hits | Hit@3 |
|---|---:|---:|
| BM25 | 11/12 | 91.67% |
| Vector Search | 12/12 | 100% |

### Observation

Vector search performed better on this particular evaluation dataset, retrieving all 12 expected chunks.

BM25 missed one question involving semantically expressed notice-period information.

This result does not establish that vector search always outperforms BM25. Performance depends on the corpus, query distribution, chunking, and evaluation data.

## Task 2 — Hybrid Search

Hybrid search combines lexical and semantic retrieval.

This experiment uses weighted Reciprocal Rank Fusion (RRF).

The RRF scoring formula is:

\[
RRF(d) = \sum_i \frac{w_i}{k + rank_i(d)}
\]

Where:

- `d` is a document.
- `w_i` is the weight assigned to a ranking.
- `k` is the RRF constant.
- `rank_i(d)` is the document's position in a ranking.

The experiment uses `k = 60`.

### Weight comparison

| BM25 weight | Vector weight | Hits | Hit@3 |
|---:|---:|---:|---:|
| 0.3 | 0.7 | 12/12 | 100% |
| 0.5 | 0.5 | 12/12 | 100% |
| 0.7 | 0.3 | 11/12 | 91.67% |

### Selected configuration

The default configuration uses:

- BM25 weight: 0.5
- Vector weight: 0.5
- RRF constant: 60

The equal-weight configuration achieved the maximum observed score while balancing both retrieval methods.

Hybrid search matched vector search on this dataset; it did not outperform it.

## Task 3 — Query Rewriting

Users often submit vague, abbreviated, or incomplete queries.

Query rewriting uses an LLM to generate alternative search queries while attempting to preserve the original intent.

This experiment uses the local `qwen2.5:1.5b` model to generate exactly three alternative queries.

The original query and the three rewritten queries are embedded and retrieved independently.

Their rankings are combined using equal-weight Reciprocal Rank Fusion.

### Results

| Strategy | Hits | Hit@3 |
|---|---:|---:|
| Original query | 9/10 | 90% |
| Query rewriting | 10/10 | 100% |

### Latency

| Measurement | Average |
|---|---:|
| Original retrieval | 2.198 seconds |
| Rewritten retrieval workflow | 11.721 seconds |
| Additional latency | 9.523 seconds |
| LLM generation | 5.356 seconds |

### Observation

Query rewriting improved retrieval from 90% to 100% on the ten vague questions.

However, the additional LLM generation introduces latency.

Generated alternatives can also drift from the original intent. Production systems should validate rewritten queries and retain the original query as a retrieval path.

## Task 4 — Hypothetical Document Embeddings (HyDE)

HyDE uses an LLM to generate a hypothetical answer or document passage related to the user's question.

Instead of embedding only the original question, the system embeds the generated hypothetical text and uses that embedding for retrieval.

### Workflow

```text
User Question
      |
      v
Local LLM
      |
      v
Hypothetical Answer
      |
      v
Embedding Model
      |
      v
Cosine Similarity
      |
      v
Top-3 Retrieved Chunks
```

### Results

| Strategy | Hits | Hit@3 |
|---|---:|---:|
| Raw question | 9/10 | 90% |
| Query rewriting | 10/10 | 100% |
| HyDE | 10/10 | 100% |

### HyDE latency

| Measurement | Average |
|---|---:|
| Hypothetical answer generation | 5.848 seconds |
| Embedding and retrieval | 2.354 seconds |
| Total HyDE workflow | 8.202 seconds |

### Where HyDE helped

The question `wfh rules?` failed with raw retrieval but succeeded with HyDE.

Expected chunk: `HR-014`.

### Where HyDE hurt

No regression was observed in this ten-question evaluation.

### Important limitation

A hypothetical answer is generated text, not verified company policy.

Even with instructions not to invent exact facts, the local LLM may generate unsupported numbers or policy details.

Therefore, HyDE should be used to improve retrieval, not as the authoritative source of the final answer.

A production RAG system must generate its final response from retrieved source documents and provide appropriate citations.

## Overall Findings

| Technique | Evaluation | Main trade-off |
|---|---|---|
| BM25 | 91.67% | Exact lexical matching |
| Vector Search | 100% | Semantic matching |
| Hybrid Search | 100% | Combines lexical and semantic rankings |
| Query Rewriting | 100% | Better vague-query retrieval, additional LLM latency |
| HyDE | 100% | Better query representation, additional generation latency |

These scores are specific to this small evaluation corpus and should not be interpreted as universal performance guarantees.

### Latency comparison caveat

The experiments reuse a local embedding cache.

Consequently, measured latency depends on whether embeddings were already cached. In particular, Task 4's raw-query timing is a warm-cache measurement and is not directly comparable with Task 3's original-query timing.

A fair production benchmark should measure all strategies with controlled cache conditions, repeated runs, and consistent hardware settings.

## When to Use Each Technique

| Technique | Suitable use case |
|---|---|
| BM25 | Exact identifiers, policy codes, names, and numerical terms |
| Vector Search | Natural-language questions and semantic paraphrases |
| Hybrid Search | Corpora where both exact terms and semantic meaning matter |
| Query Rewriting | Short, vague, abbreviated, or ambiguous questions |
| HyDE | Queries where a hypothetical document-style representation may improve semantic matching |

A practical production RAG pipeline can combine hybrid retrieval with carefully controlled query rewriting or HyDE when evaluation demonstrates a measurable benefit.

## Project Structure

```text
rag-retrieval-techniques-assessment/
|
+-- data/
|   +-- chunks.json
|   +-- evaluation_questions.json
|   +-- vague_questions.json
|
+-- task-1-bm25-vs-vector/
|   +-- src/
|   |   +-- run_comparison.py
|   +-- results/
|       +-- comparison_results.json
|
+-- task-2-hybrid-search/
|   +-- src/
|   |   +-- run_hybrid.py
|   +-- results/
|       +-- hybrid_results.json
|
+-- task-3-query-rewriting/
|   +-- src/
|   |   +-- run_rewriting.py
|   +-- results/
|       +-- rewriting_results.json
|
+-- task-4-hyde/
|   +-- src/
|   |   +-- run_hyde.py
|   +-- results/
|       +-- hyde_results.json
|
+-- tests/
|   +-- test_retrieval.py
|
+-- requirements.txt
+-- .gitignore
+-- README.md
```

The local embedding cache is generated during execution and excluded from Git.

## Setup and Execution

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd rag-retrieval-techniques-assessment
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Install and start Ollama

Ensure Ollama is installed and running locally.

Pull the required models:

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
```

The scripts expect the Ollama service at:

```text
http://localhost:11434
```

### 5. Run the experiments

Run these commands from the project root, in order:

```powershell
python task-1-bm25-vs-vector\src\run_comparison.py

python task-2-hybrid-search\src\run_hybrid.py

python task-3-query-rewriting\src\run_rewriting.py

python task-4-hyde\src\run_hyde.py
```

Task 2, Task 3, and Task 4 reuse the Task 1 embedding cache. Run the experiments in the listed order.

### 6. Run automated tests

```powershell
pytest -v
```

## Automated Testing

The project includes 11 automated tests covering:

- Text tokenization.
- Cosine similarity calculations.
- Zero-magnitude query handling.
- Reciprocal Rank Fusion.
- RRF weight validation.
- Empty ranking handling.
- Ranked document retrieval.
- Consistency of saved experiment results.

The tests run locally without requiring Ollama inference.

## Future Improvements

- Evaluate on a larger and more diverse document collection.
- Add Recall@K, MRR, and NDCG metrics.
- Benchmark cold-cache and warm-cache latency separately.
- Add a cross-encoder reranking stage.
- Test query rewriting with intent-preservation checks.
- Compare HyDE against original-query and hybrid retrieval.
- Introduce metadata filtering and document-level access control.
- Integrate the best-performing retrieval strategy into a complete RAG pipeline.

## Conclusion

This project demonstrates how lexical retrieval, dense vector search, hybrid ranking, query rewriting, and HyDE can improve information retrieval in RAG systems.

The experiments highlight an important engineering trade-off: higher retrieval quality can introduce additional inference latency and complexity.

The best retrieval strategy should be selected using representative evaluation data, measured performance, and the requirements of the target application.
