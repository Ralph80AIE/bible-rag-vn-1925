
# System Architecture

## 1. Overview

This project implements an **end-to-end Semantic search and retrieval-augmented generation (RAG) system** over the **Vietnamese Bible (1925 translation)**.

The system is architected as a **modular, production-grade NLP pipeline**, designed around the following principles:

* Sentence-first canonical data
* Chunk-centric semantic indexing
* Batch-oriented embedding
* Pluggable vector stores
* Strictly grounded RAG generation

The architecture explicitly separates:

* Canonical textual data (PostgreSQL)
* Derived semantic artifacts (vector indexes)
* Stateless NLP processing stages

This separation ensures **reproducibility, debuggability, and long-term maintainability.**

## 2. High-Level Architecture

```mermaid
flowchart TD
    A[[
        PostgreSQL 
        Canonical Text Data
    ]]
    B[["
        Data Access Layer 
    (Repository)"
    ]]
    C[["
        Sentence Normalization  
    (Normalizer)"
    ]]
    D[["
        Chunking Engine 
        (Chunker)"
    ]]
    E[["
        Metadata Construction 
    (Metadata Builder)"
    ]]
    F[["
        Embedding Engine 
    (Batch Embedder)"
    ]]
    G[["
        Vector Store 
    (Pinecone / pgvector)"
    ]]
    H[["
        RAG Pipeline 
        (Retrieval + Generation)"
    ]]

    A --> B --> C --> D --> E --> F --> G --> H
```

## 3. Data Architecture

### 3.1 Canonical Data Store (PostgreSQL)

PostgreSQL is used as the **single source of truth** for all structured textual data.

The database is assumed to contain:

* Fully ingested and normalized Bible text
* Rich relational structure (book, chapter, stories/sections, Sentences (verse-level granularity))
* Pre-normalized text
* Optional semantic metadata (themes, cross-references)

The NLP pipeline **does not perform raw data ingestion** (e.g., TXT → CSV → DB).
This separation ensures:

* Clean separation of ETL vs NLP
* Stable upstream contracts
* Reduced blast radius for schema changes

### 3.2 Minimal Data Contract for NLP

Only the following logical fields are required by the NLP pipeline:

* `sentence_id`
* `normalized_text`
* `book`
* `chapter`
* `story`
* `verse`
* `testament`

This minimal contract allows the NLP system to remain **agnostic to database schema complexity**.

## 4. Preprocessing & Chunking Strategy

### 4.1 Preprocessing

Preprocessing focuses on **preserving semantic and theological meaning**, especially important for:

* Vietnamese religious language
* Older translation styles (1925 edition)

Key principles:

* Preserve diacritics
* Avoid aggressive lemmatization
* Normalize Unicode consistently

### 4.2 Chunking

Chunking is primarily performed at the **verse level**, with optional grouping of adjacent verses.

Each chunk includes:

* Text content
* Canonical identifiers (book, chapter, verse range)
* Testament label (Old / New)

This approach ensures:

* High retrieval precision
* Clear traceability to original text
* Reduced hallucination risk during generation

## 5. Embedding Architecture

### 5.1 Embedding Models

Sentence-level embeddings are generated using **multilingual semantic embedding models**, such as:

* `intfloat/multilingual-e5-base`
* `text-embedding-3-small  (OpenAI)`
* Other SentenceTransformer-compatible models

All embeddings are:

* Versioned
* Reproducible
* Regenerable on demand

### 5.2 Incremental Embedding

The system supports **incremental embedding updates**, allowing:

* Re-embedding only new or modified verses
* Model upgrades without full re-indexing
* Efficient pipeline re-execution

## 6. Vector Store Design

Vector databases are treated as **interchangeable infrastructure components**.

Supported backends:

* **Pinecone** (managed, cloud-scale)
* **pgvector** (PostgreSQL-native, open-source)

Each vector entry contains:

* Embedding vector
* Sentence identifier
* Rich metadata for filtering (book, testament, theme)

This design enables:

* Metadata-aware semantic search
* Flexible backend switching
* Clear separation between data storage and semantic indexing

## 7. Retrieval & RAG Pipeline

### 7.1 Semantic Retrieval

User queries are embedded and used to perform **top-k semantic search** over the vector index.

Optional filters:

* Testament (Old / New)
* Specific book(s)
* Theme or category (if available)

### 7.2 Retrieval-Augmented Generation (RAG)

Retrieved passages are assembled into a **context window**, which is then passed to a large language model (LLM).

The LLM is instructed to:

1. Explain the literal meaning of the verses
2. Provide symbolic or thematic interpretation when applicable
3. Remain grounded strictly in the retrieved context

If no relevant context is found, the system returns a **graceful fallback response** rather than speculative output.

#### RAG Pipeline – Sequence Diagram

```mermaid
sequenceDiagram
    participant U as User
    participant Q as QueryPipeline
    participant S as SemanticSearch
    participant V as VectorStore
    participant C as ContextBuilder
    participant A as AnswerGenerator
    participant L as LLM

    U->>Q: Question
    Q->>S: Interpreted Query
    S->>V: Vector Search
    V-->>S: Top-k Chunks
    S->>C: Chunks
    C->>A: Context
    A->>L: Prompt + Context
    L-->>A: Answer
    A-->>U: Final Answer
```

## 8. Design Principles & Rationale

This architecture follows several key principles:

* **Single Source of Truth**
  Relational data remains authoritative; vector indexes are derived artifacts.

* **Loose Coupling**
  Models, databases, and pipelines can be swapped independently.

* **Faithfulness First**
  Retrieval quality and grounding are prioritized over creative generation.

* **Production Readiness**
  Incremental updates, configuration-driven components, and clear boundaries are built in from the start.

## 9. Limitations

* Semantic interpretation quality depends on embedding coverage for Vietnamese religious language
* The system does not replace scholarly theological interpretation
* RAG outputs are limited to retrieved context and may omit broader doctrinal perspectives

## 10. Future Extensions

* Cross-reference-aware retrieval
* Theme-driven semantic navigation
* Knowledge graph integration
* Multilingual alignment (Vietnamese ↔ English Bible)

## End of document
