"""
Book Indexing Pipeline: Text Chunking and Vectorization into FAISS Vector Store.
Supports indexing any Bengali book from scraped chapters JSON.
"""

import os
import sys
import json
import time
from typing import List, Dict, Any, Optional, Callable

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.chunker import chunk_chapters
from src.vector_store import (
    build_faiss_vector_store,
    DEFAULT_EMBEDDING_MODEL,
    ALT_EMBEDDING_MODEL
)

def index_book_from_chapters(
    chapters: List[Dict[str, Any]],
    index_output_dir: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    strategy: str = "bengali_standard",
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    progress_callback: Optional[Callable[[str, float], None]] = None
):
    """
    Chunks a list of chapters and builds a FAISS vector store saved in index_output_dir.
    """
    if progress_callback:
        progress_callback("বাংলা দাঁড়ি-সচেতন টেক্সট চাঙ্কিং চলছে...", 0.7)
        
    documents = chunk_chapters(
        chapters,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy
    )
    
    if progress_callback:
        progress_callback(f"{len(documents)}টি টেক্সট খণ্ডের ভেক্টর এম্বেডিং তৈরি হচ্ছে...", 0.85)
        
    vector_store = build_faiss_vector_store(
        documents=documents,
        embedding_model_name=embedding_model_name,
        index_path=index_output_dir
    )
    
    book_title = chapters[0].get("book_title", "অজানা বই") if chapters else "অজানা বই"
    
    # Save metadata summary
    summary_path = os.path.join(index_output_dir, "index_metadata.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "book_title": book_title,
            "total_chapters": len(chapters),
            "total_chunks": len(documents),
            "strategy": strategy,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "embedding_model": embedding_model_name,
            "created_at": time.time()
        }, f, ensure_ascii=False, indent=2)
        
    if progress_callback:
        progress_callback("ভেক্টর ডাটাবেস ইনডেক্সিং সম্পূর্ণ!", 1.0)
        
    return vector_store, documents

def index_book(
    json_path: str = "data/chander_pahar_full.json",
    index_output_dir: str = "data/faiss_index",
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    strategy: str = "bengali_standard",
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
):
    """Load scraped chapters from file and index into FAISS."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Book JSON not found at {json_path}. Run crawler first.")
        
    print(f"Loading book data from {json_path}...")
    with open(json_path, "r", encoding="utf-8") as f:
        chapters = json.load(f)
        
    print(f"Total chapters loaded: {len(chapters)}")
    vector_store, docs = index_book_from_chapters(
        chapters=chapters,
        index_output_dir=index_output_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy,
        embedding_model_name=embedding_model_name
    )
    print(f"FAISS indexing completed with {len(docs)} chunks at {index_output_dir}")
    return vector_store

if __name__ == "__main__":
    index_book()
