"""
rag_pipeline.py

Retrieval-Augmented Generation (RAG) pipeline
for Vietnamese Bible (1925 translation)

Embedding unit : sentence
Logical unit  : story

Pipeline:
User Question
  -> Semantic Search (sentence-level)
  -> Context Assembly (story-aware)
  -> Prompt Construction
  -> LLM Answer Generation
  -> Citation & Explanation
"""

from typing import List, Dict, Any
from dataclasses import dataclass
import logging

from src.core.config_loader import load_yaml_config
from src.embedding.embedder import EmbeddingModel
from src.llm.llm_client import LLMClient
from src.data.postgres import (
    get_postgres_connection,
    fetch_story_context_by_sentence_uids,
)
from src.vector_store.base import VectorStore
from src.vector_store.pinecone_store import PineconeVectorStore


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

TOP_K = 8
PIPELINE_VERSION = "v1.0"
MAX_CONTEXT_SENTENCES = 12

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Data structures
# -------------------------------------------------------------------

@dataclass
class RAGContextSentence:
    sentence_uid: str
    story_uid: str
    sentence_index: int
    text: str
    book: str
    chapter: int
    score: float


@dataclass
class RAGAnswer:
    question: str
    answer: str
    citations: List[Dict[str, Any]]
    explanation: str


# -------------------------------------------------------------------
# Vector store factory
# -------------------------------------------------------------------

def create_vector_store(config: dict) -> VectorStore:
    backend = config["backend"]

    if backend == "pinecone":
        return PineconeVectorStore(config["pinecone"])

    raise ValueError(f"Unsupported vector store backend: {backend}")


# -------------------------------------------------------------------
# Prompt builder
# -------------------------------------------------------------------

def build_prompt(
    question: str,
    context_sentences: List[RAGContextSentence]
) -> str:
    """
    Construct a theology-safe, citation-aware prompt.
    """

    context_block = "\n".join(
        f"- ({s.book} {s.chapter}:{s.sentence_index}) {s.text}"
        for s in context_sentences
    )

    prompt = f"""
Bạn là một học giả Kinh Thánh, sử dụng bản dịch tiếng Việt năm 1925.
Chỉ sử dụng thông tin từ Kinh Thánh được cung cấp dưới đây.
Không suy đoán, không thêm thông tin ngoài văn bản.

### Câu hỏi
{question}

### Các đoạn Kinh Thánh liên quan
{context_block}

### Yêu cầu trả lời
1. Trả lời trực tiếp và súc tích câu hỏi.
2. Giải thích ý nghĩa thần học hoặc ẩn ý (nếu có), nhưng phải dựa trên văn bản.
3. Trích dẫn rõ sách, chương, câu.

### Trả lời
"""
    return prompt.strip()


# -------------------------------------------------------------------
# RAG pipeline
# -------------------------------------------------------------------

def rag_answer(
    question: str,
    top_k: int = TOP_K
) -> RAGAnswer:
    logger.info("Starting RAG pipeline")

    # 1. Load configs
    embedding_config = load_yaml_config("config/embedding.yaml")
    vector_config = load_yaml_config("config/vector_store.yaml")
    llm_config = load_yaml_config("config/llm.yaml")
    db_config = load_yaml_config("config/database.yaml")

    # 2. Initialize components
    embedder = EmbeddingModel(
        model_name=embedding_config["model_name"]
    )

    vector_store = create_vector_store(vector_config)
    llm = LLMClient(llm_config)

    # 3. Embed question
    query_vector = embedder.embed_query(question)

    # 4. Semantic search (sentence-level)
    matches = vector_store.query(
        vector=query_vector,
        top_k=top_k,
        filters={
            "language": "vi",
            "translation": "1925",
        },
        include_metadata=True,
    )

    if not matches:
        logger.warning("No relevant passages found")
        return RAGAnswer(
            question=question,
            answer="Không tìm thấy đoạn Kinh Thánh phù hợp.",
            citations=[],
            explanation=""
        )

    # 5. Fetch contextual sentences (story-aware)
    sentence_uids = [m["id"] for m in matches]

    pg_conn = get_postgres_connection(db_config)
    context_rows = fetch_story_context_by_sentence_uids(
        pg_conn,
        sentence_uids=sentence_uids,
        max_sentences=MAX_CONTEXT_SENTENCES,
    )

    context_sentences: List[RAGContextSentence] = []

    for row, match in zip(context_rows, matches):
        context_sentences.append(
            RAGContextSentence(
                sentence_uid=row["sentence_uid"],
                story_uid=row["story_uid"],
                sentence_index=row["sentence_index"],
                text=row["text_clean"],
                book=row["book_name_en"],
                chapter=row["chapter_no"],
                score=match["score"],
            )
        )

    # 6. Build prompt
    prompt = build_prompt(question, context_sentences)

    # 7. Generate answer from LLM
    logger.info("Generating answer from LLM")
    answer_text = llm.generate(prompt)

    # 8. Build citations
    citations = [
        {
            "book": s.book,
            "chapter": s.chapter,
            "sentence_index": s.sentence_index,
            "sentence_uid": s.sentence_uid,
            "score": round(s.score, 4),
        }
        for s in context_sentences
    ]

    # 9. Assemble response
    return RAGAnswer(
        question=question,
        answer=answer_text,
        citations=citations,
        explanation=(
            "Phần giải thích được xây dựng dựa trên ngữ cảnh "
            "và sự liên kết giữa các câu Kinh Thánh."
        )
    )


# -------------------------------------------------------------------
# CLI demo
# -------------------------------------------------------------------

if __name__ == "__main__":
    question = "Đức tin là gì theo Kinh Thánh?"

    response = rag_answer(question)

    print("\n=== ANSWER ===")
    print(response.answer)

    print("\n=== CITATIONS ===")
    for c in response.citations:
        print(
            f"{c['book']} {c['chapter']}:{c['sentence_index']} "
            f"(score={c['score']})"
        )
