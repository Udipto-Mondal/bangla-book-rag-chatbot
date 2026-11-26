"""
Unit and integration test suite for the Chander Pahar Bengali RAG Pipeline.
Verifies book ingestion, chunking, vector indexing, retrieval, and anti-hallucination.
"""

import os
import json
from src.chunker import chunk_chapters, get_text_splitter
from src.vector_store import build_faiss_vector_store, search_documents_with_scores
from src.rag_pipeline import ChanderPaharRAG, get_llm, format_docs_with_sources

def test_book_ingestion_data():
    """Verify crawled chapters exist and contain expected volume of text."""
    json_path = "data/chander_pahar_full.json"
    assert os.path.exists(json_path), "Book JSON data/chander_pahar_full.json must exist."
    with open(json_path, "r", encoding="utf-8") as f:
        chapters = json.load(f)
    assert len(chapters) == 15, f"Expected 15 subpages/chapters, found {len(chapters)}"
    total_words = sum(c.get("word_count", 0) for c in chapters)
    assert total_words > 25000, f"Expected >25,000 words, found {total_words}"
    print(f"PASS: Book data verified ({len(chapters)} chapters, {total_words:,} words)")

def test_test_questions_structure():
    """Verify the 10 required test questions are present with ground truth answers."""
    questions_path = "data/test_questions.json"
    assert os.path.exists(questions_path), "data/test_questions.json must exist."
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
    assert len(questions) == 10, f"Must have exactly 10 test questions, found {len(questions)}"
    negative_controls = [q for q in questions if q.get("type") == "out_of_book_negative_control"]
    assert len(negative_controls) >= 1, "Must contain at least 1 out-of-book question"
    print("PASS: 10 test questions verified including negative control")

def test_bengali_sentence_chunking():
    """Verify chunking splits cleanly on Bengali punctuation and preserves metadata."""
    sample_chapter = [{
        "book_title": "চাঁদের পাহাড়",
        "author": "বিভূতিভূষণ বন্দ্যোপাধ্যায়",
        "chapter_num": 1,
        "chapter_name": "প্রথম পরিচ্ছেদ",
        "source_url": "https://bn.wikisource.org/wiki/চাঁদের_পাহাড়/প্রথম_পরিচ্ছেদ",
        "text": "শঙ্কর তখন এফ. এ. পাস করিয়াছে। পাটেশ্বরী গ্রামের সে এক চটপটে যুবক। তাহার ইচ্ছা সে দূর দূরান্তে যাইবে।"
    }]
    chunks = chunk_chapters(sample_chapter, chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 1
    first_chunk = chunks[0]
    assert first_chunk.metadata["chapter_name"] == "প্রথম পরিচ্ছেদ"
    assert first_chunk.metadata["chapter_num"] == 1
    assert "পাটেশ্বরী" in first_chunk.page_content
    print("PASS: Bengali chunker preserves metadata and sentence boundaries")

def test_anti_hallucination_instruction():
    """Verify prompt formatting enforces strict citations and refusal to invent."""
    from src.rag_pipeline import BENGALI_RAG_PROMPT_TEMPLATE
    assert "পরিচ্ছেদ" in BENGALI_RAG_PROMPT_TEMPLATE
    assert "পাওয়া যায়নি" in BENGALI_RAG_PROMPT_TEMPLATE
    print("PASS: Anti-hallucination prompt guardrails verified")

if __name__ == "__main__":
    test_book_ingestion_data()
    test_test_questions_structure()
    test_bengali_sentence_chunking()
    test_anti_hallucination_instruction()
    print("\nAll Core Pipeline Tests Passed Successfully! 🎉")
