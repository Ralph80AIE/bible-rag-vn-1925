# Limitations and Future Work

## 1. Purpose of This Document

This document outlines the **current limitations** of the system and identifies **potential directions for future improvement**.

The intent is not to present the system as complete, but rather to:

* Demonstrate awareness of technical constraints
* Clarify deliberate scope boundaries
* Highlight realistic and incremental extension paths

## 2. Current Limitations

### 2.1 Embedding Coverage for Vietnamese Religious Language

The system relies on general-purpose multilingual embedding models.

While these models perform reasonably well for Vietnamese, they may:

* Miss subtle theological or symbolic nuances
* Underrepresent archaic or Hán–Việt vocabulary
* Struggle with metaphor-heavy passages

This limitation affects semantic recall more than precision.

### 2.2 Verse-Level Chunk Granularity

Verse-level chunking improves traceability and faithfulness but introduces trade-offs:

* Limited contextual span for isolated verses
* Dependence on downstream context assembly
* Potential fragmentation of longer narrative passages

Although mitigated during RAG, this remains a structural constraint.

### 2.3 Retrieval Quality Bounds RAG Output Quality

The RAG pipeline is retrieval-first by design.

As a result:

* Poor retrieval leads directly to poor generation
* The system does not attempt to compensate for missing context through speculation

This behavior is intentional but limits answer completeness in edge cases.

### 2.4 Absence of Theological Authority

The system provides **text-grounded explanations**, not doctrinal interpretation.

Limitations include:

* No validation against specific theological schools
* No prioritization of denominational interpretations
* No claim of religious authority

This constraint is deliberate to maintain neutrality.

### 2.5 Lack of Automated Ground Truth Evaluation

Current evaluation relies primarily on:

* Manual inspection
* Qualitative relevance assessment

There is no automated benchmark for:

* Semantic retrieval accuracy
* Faithfulness scoring
* Hallucination detection

This limits quantitative performance reporting.

### 2.6 Static Data Assumptions

The system assumes relatively static canonical text.

While incremental embedding is supported, the architecture does not currently handle:

* Frequent text revisions
* Parallel canonical versions
* Dynamic annotation updates

### 3. Out-of-Scope Limitations (By Design)

The following constraints are intentional and reflect **explicit non-goals**:

* Raw text ingestion (OCR, PDF parsing)
* Database schema evolution
* User-facing content moderation
* Complex UI or frontend interaction
* Real-time inference optimization

These areas were excluded to preserve focus on core NLP and RAG functionality.

## 4. Future Work

### 4.1 Domain-Specific Embedding Fine-Tuning

Potential improvements include:

* Fine-tuning embeddings on Bible-specific parallel passages
* Contrastive learning using cross-referenced verses
* Incorporating theological synonym dictionaries

This could improve semantic recall for symbolic concepts.

### 4.2 Cross-Reference-Aware Retrieval

The system could leverage existing cross-reference data to:

* Expand retrieval context beyond local similarity
* Surface thematically linked verses
* Improve narrative continuity

This would introduce graph-aware retrieval capabilities.

### 4.3 Hybrid Retrieval (Dense + Sparse)

Combining:

* Dense embeddings (semantic similarity)
* Sparse methods (keyword or BM25)

could improve robustness, especially for:

* Proper names
* Rare entities
* Exact phrase queries

### 4.4 Thematic and Conceptual Navigation

Future versions may support:

* Theme-driven exploration
* Concept clustering across books
* High-level semantic summaries

This would shift the system from pure lookup toward **semantic exploration**.

### 4.5 Multilingual Alignment

Aligning the Vietnamese text with:

* English Bible translations
* Other language versions

would enable:

* Cross-lingual semantic search
* Comparative textual analysis
* Multilingual RAG

### 4.6 Automated Evaluation Framework

Potential evaluation enhancements include:

* Human-labeled relevance sets
* Faithfulness scoring using reference-based metrics
 Retrieval diagnostics and error analysis dashboards

This would support more rigorous system assessment.

### 4.7 Knowledge Graph Integration

A structured knowledge graph could represent:

* Entities
* Themes
* Relationships between verses

This would enable:

* Explainable reasoning paths
* Graph-augmented retrieval
* Concept-level queries

## 5. Summary

The system is intentionally designed as a **focused, modular NLP application** rather than a comprehensive theological platform.

Current limitations reflect:

* Language and domain constraints
* Deliberate scope decisions
* Engineering trade-offs prioritizing faithfulness and clarity

Future work emphasizes **incremental, technically grounded extensions** rather than speculative features.

## End of document
