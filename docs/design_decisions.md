# Design Decisions

## 1. Purpose of This Document

This document records the **key architectural and technical decisions** made during the design of the system.

The intent is to:

* Explain why specific approaches were chosen
* Make trade-offs explicit
* Provide transparency for future extension or refactoring

The focus is on **NLP, semantic retrieval, and RAG system design**, rather than implementation details.

## 2. PostgreSQL as the Canonical Data Store

### Decision

Use **PostgreSQL** as the single source of truth for all structured Bible text and metadata.

### Rationale

* Relational structure naturally represents books, chapters, and verses
* Strong consistency and stable identifiers
* Mature ecosystem and tooling
* Supports extensions such as pgvector if needed

### Trade-offs

* Requires explicit data loading and schema management
* Slightly higher complexity compared to file-based datasets

### Alternatives Considered

* Flat files (.txt, .json)
* Document stores (e.g., MongoDB)

PostgreSQL was chosen for **data integrity and long-term maintainability**.

## 3. Separation of Canonical Data and Vector Indexes

### Decision

Treat vector databases as **derived, non-authoritative indexes**.

### Rationale

* Vector indexes can be regenerated at any time
* Embeddings depend on model versions and preprocessing
* Clear separation simplifies debugging and re-indexing

### Trade-offs

* Requires synchronization logic between DB and vector store
* Slight increase in pipeline complexity

This aligns with **modern AI system architecture practices**.

## 4. Verse-Level Chunking Strategy

### Decision

Chunk text primarily at the **verse level**, with optional grouping of adjacent verses.

#### Rationale

* Preserves semantic granularity
* Allows precise attribution of answers
* Reduces hallucination risk in RAG

#### Trade-offs

* Short chunks may reduce contextual richness
* Requires careful context assembly during RAG

#### Alternatives Considered

* Chapter-level chunking
* Fixed token-length chunking

Verse-level chunking was selected to balance precision and traceability.

## 5. Multilingual Embedding Models

### Decision

Use **multilingual sentence embedding models** (e.g., E5 family).

### Rationale

* Vietnamese is a low-resource language in many NLP benchmarks
* Multilingual models provide stronger cross-lingual semantic coverage
* Supports future multilingual alignment (VN ↔ EN)

### Trade-offs

* Slightly lower performance compared to monolingual models in high-resource languages
* Larger model size and inference cost

### Alternatives Considered

* Vietnamese-only embedding models
* TF-IDF or classical vectorization methods

Modern embedding models were chosen to enable **semantic-level retrieval**.

## 6. Versioned Embeddings

### Decision

Explicitly version embedding models and generated vectors.

### Rationale

* Embeddings are model-dependent artifacts
* Enables reproducibility and controlled upgrades
* Prevents silent degradation when models change

### Trade-offs

* Requires embedding metadata management
* Slight increase in storage usage
* This decision supports **production-grade lifecycle management**.

## 7. Vector Store Backend Abstraction

### Decision

Abstract vector store operations behind a common interface.

### Rationale

* Allows switching between Pinecone and pgvector
* Decouples retrieval logic from infrastructure choices
* Improves testability and portability

### Trade-offs

* Additional abstraction layer
* Backend-specific features may be underutilized

The abstraction favors **flexibility over tight coupling**.

## 8. Metadata-Aware Retrieval

### Decision

Store rich metadata alongside embeddings and support metadata-based filtering during retrieval.

### Rationale

* Enables constrained search (e.g., Old vs New Testament)
* Improves retrieval relevance
* Supports future thematic or genre-based exploration

### Trade-offs

* Slightly more complex indexing logic
* Larger metadata payloads in vector store
* This design supports context-aware semantic search.

## 9. Retrieval-Augmented Generation (RAG) over Pure Generation

### Decision

Adopt a retrieval-first, RAG-based approach instead of free-form generation.

### Rationale

* Minimizes hallucination
* Ensures answers are grounded in canonical text
* Improves transparency and traceability

### Trade-offs

* Output quality depends on retrieval quality
* Limited creative interpretation
* This approach aligns with **faithfulness and explainability requirements**.

## 10. Conservative Prompt Design

### Decision

Use prompts that emphasize:

* Literal interpretation first
* Explicit grounding in retrieved verses
* Controlled symbolic explanation

### Rationale

* Religious texts require careful handling
* Avoids speculative or doctrinally biased outputs
* Improves trustworthiness

### Trade-offs

* Less expressive or creative responses
* Requires careful prompt tuning

Prompt conservatism is intentional and aligned with project goals.

## 11. Configuration-Driven System Design

### Decision

Externalize key parameters (models, chunk size, vector backend) into configuration files.

### Rationale

* Simplifies experimentation
* Avoids hard-coded dependencies
* Supports reproducibility

### Trade-offs

* Requires configuration management discipline
* Slightly steeper learning curve for new contributors

This decision supports **clean separation of code and configuration**.

## 12. Explicit Non-Goals

The following were deliberately excluded from the system design:

* Raw text ingestion and ETL pipelines
* Theological authority or doctrinal validation
* User authentication or access control
* UI-heavy application logic

These exclusions help maintain **focus and clarity**.

## 13. Summary

The system design reflects a set of conscious trade-offs aimed at:

* Faithful semantic retrieval
* Modular and maintainable architecture
* Production-ready AI engineering practices

Each decision prioritizes **clarity, reproducibility, and trustworthiness** over unnecessary complexity.

## End of document
