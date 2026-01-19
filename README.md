# Vietnamese Bible Semantic Search & RAG System (1925 Translation)

**End-to-End NLP & RAG Pipeline with Sentence-Level Embeddings,
Story-Aware Context Retrieval, and Citation-Grounded Generation** 

## Overview

This project implements a **production-oriented NLP system** for semantic search and question answering over the Vietnamese Bible (1925 translation).

Unlike typical demo RAG projects, this system is designed with:

* Structured canonical data (PostgreSQL as source of truth)
* Sentence-level semantic embeddings (optional)
* Story-aware context expansion
* Explainable retrieval with citations
* Incremental indexing & pipeline versioning

The project is intended as a **portfolio-grade demonstration** of AI Engineering skills in **NLP pipelines, vector databases, and Retrieval-Augmented Generation (RAG)**.

## Key Design Principles

### PostgreSQL is authoritative

Vector databases are treated as derived indexes, not primary storage.

### Sentence is the logical unit

Sentences preserve canonical order, citation integrity, and theological meaning. They act as the parent unit for chunking and retrieval grounding.

### Chunker is the embedding unit

Each sentence is segmented into one or more semantic chunks.
Each chunk corresponds to exactly one vector in the vector database.

This design balances:
* semantic expressiveness
* retrieval precision
* explainable citation back to sentence & story

### Indexing is incremental & versioned

Designed for real-world ML system lifecycle management.

## System Architecture

```text
PostgreSQL (Canonical Text)
   |
   |-- sentence -- chunker -- chunks (1..n per sentence)
   |
Embedding Pipeline (sentences/chunks)
   |
   |--embedder.embed_batch(chunk_texts)
   |
Vector Database (Pinecone / pgvector)
   |
Semantic Search (chunk-level)
   |
Story-aware Context Assembly
   |
LLM (RAG)
   |
Answer + Citation + Explanation
```

## Repository Structure

```text
bible-rag-vn-1925/
|
|── README.md
|
├── docs/
│   ├── architecture.md
│   ├── data_assumptions.md
│   ├── design_decisions.md
│   └── limitations_and_future_work.md
│
├── config/
│   ├── database.yaml
│   ├── embedding.yaml
│   ├── vector_store.yaml
│   └── rag.yaml
│
├── src/
│   ├── core/                   # Config & utilities
|        |── config_loader.py
|        |── logger.py
|        └── models.py          
│   ├── data/                   # PostgreSQL access layer
|        |── repository.py
|        |── postgres_loader.py
|        └── filters.py
│   ├── preprocessing/          # Normalization logic
|        |── normalizer.py
|        |── chunker.py
|        └── metadata_builder.py
│   ├── embedding/              # Embedding model abstraction
|        |── embedder.py
|        └── embedding_version.py
│   ├── vector_store/           # Pinecone / pgvector adapters
|        |── base.py
|        |── pinecone_store.py
|        └── pgvector_store.py
│   |── retrieval/              # Semantic search
|        |── semantic_search.py
|        └── reranker.py
|   |── rag/                    # results for prompt
|        |── context_builder.py
|        └── answer_generator.py
|   |── pipelines/
|        |── build_index.py          # Full corpus indexing
|        |── incremental_index.py    # Incremental / versioned
|        |── query_pipeline.py       # Semantic Search 
|        |── rag_pipeline.py         # Retrieval-Augmented Generation
|        └── semantic_explain.py     # Advance explains
│
├── notebooks/
│   ├── b01_data_sampling.ipynb     
│   ├── 02_embedding_experiments.ipynb   
│   ├── 03_retrieval_evaluation.ipynb
│   └── README.md         
│
|── app/
|     ├── streamlit_app.py
|     └── ui_utils.py
|
├── test/
│   ├── test_preprocessing.py
│   ├── test_embedding.py
│   ├── test_retrieval.py
│   └── test_pipeline_smoke.py 
│
├── scripts/
│   ├── init_vector_index.py
│   └── health_check.py
|
├── prompts/
│   ├── prompt_templates.yaml
│   ├── prompt_versions.yaml
│   └── prompt_manager.py
│
|── requirements.txt
|── .env.example
|── .gitignore
|── LICENSE/
```

## Data Model (High-Level)

| Entity       | Purpose                  |
|------------|------------------------------|
| book_group, book, chapter  | Canonical hierarchy     |
| story   | Logical narrative unit      |
| sentence     | Canonical textual unit   |
| chunk (derived)     | chunk (derived)   |
| embedding     | Indexing & pipeline tracking   |
 
  **Vectors are not stored in PostgreSQL.**

The *embedding* table tracks what *has been indexed*, not the vectors themselves.

## Data & Index

This repository does not include raw data, vector indexes, or embeddings.
All indexes are generated via pipelines in `/src/pipelines`.

## Pipelines

### 1. Build Index

Indexes semantic chunks derived from sentences into the vector database.

```ruby
    python pipelines/build_index.py
```

### 2. Incremental Index

Indexes only sentences that:

* are new
* or missing embeddings
* or belong to a new pipeline / embedding version

```ruby
    python pipelines/incremental_index.py
```

### 3. Semantic Search

Performs chunk-level semantic retrieval with sentence & story-aware aggregation.

```ruby
    python pipelines/query_pipeline.py
```

### 4. RAG (Question Answering)

Retrieves relevant passages and generates answers with citations.

```ruby
    python pipelines/rag_pipeline.py
```

Example output:

* Answer grounded in scripture
* Explicit book / chapter / sentence references
* No hallucinated content

### Example Use Cases

“Đức tin là gì theo Kinh Thánh?”

“Ý nghĩa của tình yêu thương trong Tân Ước”

“So sánh sự cứu rỗi trong các sách Phúc Âm”

### Environment

* Python >= 3.10
* CPU-only supported

### Configuration

Copy `.env.example` to `.env` and fill in required values.

```bash
cp .env.example .env
```

### Technologies Used

* Python 3.10+
* PostgreSQL (canonical data store)
* Pinecone / pgvector (vector search)
* Sentence Transformers / OpenAI embeddings
* LLM (OpenAI / compatible APIs)

### Safety & Explainability

* Prompt enforces context-only answers
* Mandatory citation for every response
* Clear separation between retrieval and generation
* No training or fine-tuning on copyrighted content

### Limitations

* No multi-translation alignment (yet)
* No verse-level cross-translation comparison
* No automated theological ontology

See **docs/limitations_and_future_work.md**
 for details.

### Future Work

* Cross-translation semantic alignment
* Theological concept graph
* Explainability scoring (“why this passage?”)
* UI demo (Streamlit / Next.js)

### Author & Intent

This project was built as a **portfolio-quality system** to demonstrate:

* End-to-end NLP system design
* Vector search & RAG in production contexts
* Strong data modeling & ML lifecycle thinking

It is **not a toy demo**, but a foundation that could be extended into a real-world application.

### Contact

If you are reviewing this repository as part of a technical evaluation or interview process,
I would be happy to discuss design decisions, trade-offs, and possible extensions.

⭐ If this project is useful for your evaluation, feel free to star or fork it.
