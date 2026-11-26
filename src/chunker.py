"""
Text chunking module with Bengali-specific sentence and punctuation handling.
"""

import re
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def normalize_bengali_text(text: str) -> str:
    """Normalize Bengali text by removing hidden ZWNJ, ZWJ, and non-printable Unicode artifacts."""
    if not text:
        return ""
    # Strip ZWNJ (\u200c), ZWJ (\u200d), zero-width space (\u200b), BOM (\ufeff)
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    # Collapse irregular whitespace
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

# Bengali punctuation delimiters:
# '।' (dari / bengali full stop), '॥' (double dari), '?', '!', '\n\n', '\n', ' '
BENGALI_SEPARATORS = [
    "\n\n",
    "\n",
    "।",
    "॥",
    "?",
    "!",
    ";",
    "—",
    " ",
    ""
]

def get_text_splitter(
    strategy: str = "bengali_standard",
    chunk_size: int = 600,
    chunk_overlap: int = 100
) -> RecursiveCharacterTextSplitter:
    """
    Build a text splitter configured for Bengali prose.
    Strategies:
      - 'bengali_standard': chunk_size=600, overlap=100 (Balanced context for narrative)
      - 'bengali_fine': chunk_size=300, overlap=50 (High precision, smaller context)
      - 'bengali_coarse': chunk_size=1000, overlap=150 (Broader chapter context)
      - 'character_fixed': standard splitting without punctuation awareness
    """
    if strategy == "character_fixed":
        separators = ["\n\n", "\n", " ", ""]
    else:
        separators = BENGALI_SEPARATORS
        
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
        is_separator_regex=False
    )

def chunk_chapters(
    chapters: List[Dict[str, Any]],
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    strategy: str = "bengali_standard"
) -> List[Document]:
    """
    Split chapter texts into LangChain Document objects with rich metadata.
    Preserves:
      - book_title
      - author
      - chapter_num
      - chapter_name
      - source_url
      - chunk_id
      - char_length
    """
    splitter = get_text_splitter(
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    all_chunks = []
    total_chunk_count = 0
    
    for chapter in chapters:
        chapter_text = normalize_bengali_text(chapter.get("text", ""))
        if not chapter_text.strip():
            continue
            
        chap_num = chapter.get("chapter_num")
        chap_name = chapter.get("chapter_name", "")
        book_title = chapter.get("book_title", "চাঁদের পাহাড়")
        author = chapter.get("author", "বিভূতিভূষণ বন্দ্যোপাধ্যায়")
        source_url = chapter.get("source_url", "")
        
        # Split text into chunks
        texts = splitter.split_text(chapter_text)
        
        for idx, text in enumerate(texts, 1):
            total_chunk_count += 1
            chunk_id = f"chap_{chap_num if chap_num else 'app'}_chunk_{idx:03d}"
            
            doc = Document(
                page_content=text.strip(),
                metadata={
                    "chunk_id": chunk_id,
                    "global_chunk_idx": total_chunk_count,
                    "chapter_num": chap_num,
                    "chapter_name": chap_name,
                    "book_title": book_title,
                    "author": author,
                    "source_url": source_url,
                    "char_count": len(text),
                    "strategy": strategy,
                    "chunk_size_config": chunk_size,
                    "chunk_overlap_config": chunk_overlap
                }
            )
            all_chunks.append(doc)
            
    return all_chunks
