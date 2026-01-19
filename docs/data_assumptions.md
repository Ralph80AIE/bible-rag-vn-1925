# Data Assumptions

## 1. Purpose of This Document

This document clarifies the **data-related assumptions and scope boundaries** of the project.

The goal is to:

* Explicitly define what data is assumed to exist
* Specify the minimum data contract required by the NLP pipeline
* Avoid ambiguity regarding data ingestion and ETL responsibilities

This project focuses on **natural language processing, semantic retrieval, and RAG system design**, rather than raw data ingestion.

## 2. Data Source Assumptions

The system assumes the existence of a **PostgreSQL database** that already contains the full text of the **Vietnamese Bible (1925 translation)**.

All raw data ingestion steps (e.g., converting .txt files to .csv, cleaning, and inserting into the database) are considered out of scope for this repository.

The database is treated as a **canonical and trusted data source**.

## 3. Canonical Data Characteristics

The data in PostgreSQL is assumed to meet the following criteria:

* Complete coverage of all books, chapters, and verses
* Consistent verse numbering
* Stable identifiers for sentences or verses
* Unicode-compliant Vietnamese text
* Normalized textual representations available for NLP processing

These assumptions allow the NLP pipeline to operate deterministically and reproducibly.

## 4. Logical Data Model (NLP Perspective)

From the perspective of the NLP pipeline, the underlying relational schema is abstracted into a logical view consisting of the following fields:

| Field Name | Description |
|----------|-------------|
| sentence_id  | Stable unique identifier for a verse or sentence |
| normalized_text     | Preprocessed Vietnamese text suitable for embedding |
| book      | Book name (e.g., Genesis, Matthew) |
| chapter      | Chapter number |
| story      | Story  name |
| verse      | Verse number or range |
| testament      | Old or New Testament |

Only these fields are required for embedding, retrieval, and RAG.

## 5. Optional Semantic Metadata

If available, the database may also include additional semantic structures, such as:

* Thematic annotations (e.g., faith, law, love, redemption)
* Cross-references between verses
* Book groupings or genre classifications

These elements are considered **optional enhancements** and are not required for the core NLP pipeline to function.

The system is designed to gracefully operate whether or not such metadata is present.

## 6. Data Access Patterns

The NLP pipeline interacts with PostgreSQL in a read-only manner.

Typical access patterns include:

* Batch loading of sentences for embedding
* Filtered retrieval by book, testament, or update timestamp
* Incremental selection of records that lack embeddings

The pipeline does not modify canonical text data.

## 7. Data Mutability & Versioning

Textual data in PostgreSQL is assumed to be:

* Largely immutable once ingested
* Updated only in rare cases of correction or normalization improvement

Embedding vectors, however, are considered **derived and versioned artifacts**.

* Re-embedding may occur due to:
* Embedding model changes
* Chunking strategy adjustments

Preprocessing improvements

## 8. Failure & Data Quality Expectations

The pipeline assumes:

* No missing verse text
* No duplicate sentence identifiers
* Minimal noise in normalized text

If these assumptions are violated, the pipeline may:

* Skip affected records
* Log warnings
* Require manual data validation

Automated data cleaning is intentionally kept out of scope.

## 9. Non-Goals

The following are explicitly not goals of this project:

* Raw text ingestion (TXT, PDF, OCR)
* Database schema design or optimization
* ETL orchestration
* Theological annotation or doctrinal validation

These concerns are deliberately excluded to maintain a focused and maintainable scope.

## 10. Summary

This project assumes:

* A reliable PostgreSQL database as the canonical data source
* A minimal, stable data contract for NLP
* Clear separation between data storage and semantic indexing

By enforcing these assumptions, the system remains:

* Modular
* Reproducible
* Focused on semantic search and RAG rather than data plumbing

## End of document
