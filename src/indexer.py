"""
Full Book Indexing Pipeline for Chander Pahar into FAISS Vector Store.
"""

import os
import sys
import json
import time
from typing import Optional

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.chunker import chunk_chapters
from src.vector_store import (
    build_faiss_vector_store,
    DEFAULT_EMBEDDING_MODEL,
    ALT_EMBEDDING_MODEL
)

def index_book(
    json_path: str = "data/chander_pahar_full.json",
    index_output_dir: str = "data/faiss_index",
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    strategy: str = "bengali_standard",
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
):
    """Load scraped chapters, chunk them, and index into FAISS."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Book JSON not found at {json_path}. Run crawler first.")
        
    print(f"Loading book data from {json_path}...")
    with open(json_path, "r", encoding="utf-8") as f:
        chapters = json.load(f)
        
    print(f"Total chapters loaded: {len(chapters)}")
    print(f"Chunking with strategy='{strategy}', size={chunk_size}, overlap={chunk_overlap}...")
    t0 = time.time()
    documents = chunk_chapters(
        chapters,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy
    )
    chunk_time = time.time() - t0
    print(f"Created {len(documents)} document chunks in {chunk_time:.2f}s.")
    
    # Sample chunk preview
    if documents:
        sample = documents[0]
        print(f"\n--- Sample Chunk (ID: {sample.metadata['chunk_id']}) ---")
        print(f"Chapter: {sample.metadata['chapter_name']}")
        print(f"Length: {len(sample.page_content)} characters")
        print(f"Content:\n{sample.page_content[:200]}...\n")
        
    print(f"Building FAISS vector index using embedding model: '{embedding_model_name}'...")
    t1 = time.time()
    vector_store = build_faiss_vector_store(
        documents=documents,
        embedding_model_name=embedding_model_name,
        index_path=index_output_dir
    )
    embed_time = time.time() - t1
    print(f"FAISS indexing completed in {embed_time:.2f}s!")
    print(f"Total indexed vectors: {len(documents)}")
    print(f"Saved at: {index_output_dir}")
    
    # Save metadata summary
    summary_path = os.path.join(index_output_dir, "index_metadata.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "book_title": "চাঁদের পাহাড়",
            "author": "বিভূতিভূষণ বন্দ্যোপাধ্যায়",
            "total_chapters": len(chapters),
            "total_chunks": len(documents),
            "strategy": strategy,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "embedding_model": embedding_model_name,
            "indexing_time_seconds": round(embed_time, 2)
        }, f, ensure_ascii=False, indent=2)
        
    return vector_store

if __name__ == "__main__":
    index_book()
