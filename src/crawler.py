"""
Bengali Wikisource Book Crawler (বাংলা উইকিসংকলন ক্রলার)
Supports any Bengali prose book from bn.wikisource.org.
Crawls all chapter subpages, normalizes Unicode, strips navigation artifacts,
and outputs clean JSON and text files.
"""

import json
import os
import re
import urllib.parse
import hashlib
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Optional, Tuple, Callable

WIKISOURCE_API = "https://bn.wikisource.org/w/api.php"
BASE_URL = "https://bn.wikisource.org/wiki/"
USER_AGENT = "BanglaBookRAG/1.0 (Educational RAG Assignment; bangla_rag@example.edu)"

# Canonical chapter order mapping for common Bengali book structures
CHAPTER_ORDER = [
    "প্রথম পরিচ্ছেদ",
    "দ্বিতীয় পরিচ্ছেদ",
    "তৃতীয় পরিচ্ছেদ",
    "চতুর্থ পরিচ্ছেদ",
    "পঞ্চম পরিচ্ছেদ",
    "ষষ্ঠ পরিচ্ছেদ",
    "সপ্তম পরিচ্ছেদ",
    "অষ্টম পরিচ্ছেদ",
    "নবম পরিচ্ছেদ",
    "দশম পরিচ্ছেদ",
    "একাদশ পরিচ্ছেদ",
    "দ্বাদশ পরিচ্ছেদ",
    "ত্রয়োদশ পরিচ্ছেদ",
    "চতুর্দশ পরিচ্ছেদ",
    "পঞ্চদশ পরিচ্ছেদ",
    "ষোড়শ পরিচ্ছেদ",
    "সপ্তদশ পরিচ্ছেদ",
    "অষ্টাদশ পরিচ্ছেদ",
    "ঊনবিংশ পরিচ্ছেদ",
    "বিংশ পরিচ্ছেদ",
    "পরিশিষ্ট"
]

def normalize_book_title(input_str: str) -> str:
    """Extract and normalize Bengali book title from raw title or Wikisource URL."""
    cleaned = input_str.strip()
    if "wikisource.org/wiki/" in cleaned:
        # Extract title part after /wiki/
        part = cleaned.split("wikisource.org/wiki/", 1)[1]
        part = part.split("?")[0].split("#")[0]
        cleaned = urllib.parse.unquote(part).replace("_", " ").strip()
    return cleaned

def make_slug(title: str) -> str:
    """Create a safe filesystem directory slug for any book title."""
    # Convert english characters or generate hash-based safe name for Unicode
    ascii_part = re.sub(r'[^a-zA-Z0-9_]', '', title)
    if ascii_part and len(ascii_part) > 3:
        return ascii_part.lower()[:30]
    # Otherwise generate short md5 hex
    title_hash = hashlib.md5(title.encode('utf-8')).hexdigest()[:8]
    safe_bn = re.sub(r'[\\/*?:"<>| ]', '_', title)[:25]
    return f"{safe_bn}_{title_hash}"

def clean_wikisource_html(raw_html: str) -> str:
    """Extract clean prose text from Wikisource page HTML."""
    soup = BeautifulSoup(raw_html, "html.parser")
    
    # Remove metadata, navigation bars, headers, footers, export boxes, scripts, styles
    unwanted_selectors = [
        "script", "style", "table", "div.ws-noexport", "div.noprint",
        "div.headerContainer", "div.footertemplate", "div.navigation",
        "span.mw-editsection", ".mw-jump-link", "div.licenseContainer",
        ".pagenumber", ".headerContainer", ".toc", ".ws-summary"
    ]
    for tag in soup.select(", ".join(unwanted_selectors)):
        tag.decompose()
        
    main_body = soup.find("div", class_="mw-parser-output") or soup
    
    paragraphs = []
    for elem in main_body.find_all(["p", "div"]):
        if elem.name == "div" and elem.find("p"):
            continue
        text = elem.get_text(separator=" ", strip=True)
        if text and len(text) > 10:
            # Clean footnote references, BOM, ZWNJ
            text = re.sub(r"\[\d+\]", "", text)
            text = text.replace("\ufeff", "").replace("\u200c", "").replace("\u200d", "")
            text = re.sub(r"\s+", " ", text).strip()
            paragraphs.append(text)
            
    return "\n\n".join(paragraphs)

def get_chapter_subpages(book_title: str) -> List[str]:
    """Fetch all chapter subpages from bn.wikisource.org via MediaWiki API."""
    norm_title = normalize_book_title(book_title)
    params = {
        "action": "parse",
        "page": norm_title,
        "prop": "links",
        "format": "json"
    }
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(WIKISOURCE_API, params=params, headers=headers, timeout=25)
    response.raise_for_status()
    data = response.json()
    
    if "error" in data:
        raise ValueError(f"উইকিসংকলন এপিআই ত্রুটি: {data['error'].get('info', 'Page not found')}")
        
    links = data.get("parse", {}).get("links", [])
    prefix = f"{norm_title}/"
    subpages = [
        l["*"] for l in links 
        if l["*"].startswith(prefix) and not l["*"].startswith("পাতা:") and not l["*"].startswith("নির্ঘণ্ট:")
    ]
    
    # If subpages found, sort them
    if subpages:
        def sort_key(page_title):
            chap_name = page_title.replace(prefix, "").strip()
            for idx, ordered_name in enumerate(CHAPTER_ORDER):
                if ordered_name in chap_name:
                    return (0, idx)
            # Try to match numbers in title
            nums = re.findall(r'\d+', chap_name)
            if nums:
                return (1, int(nums[0]))
            return (2, chap_name)
            
        subpages.sort(key=sort_key)
        return subpages
        
    # If no subpages starting with prefix, check if the page itself has prose
    return [norm_title]

def crawl_chapter(page_title: str, book_title: str = None, author: str = "") -> Dict[str, Any]:
    """Fetch and parse one chapter subpage."""
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json"
    }
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(WIKISOURCE_API, params=params, headers=headers, timeout=25)
    response.raise_for_status()
    data = response.json()
    
    raw_html = data.get("parse", {}).get("text", {}).get("*", "")
    clean_text = clean_wikisource_html(raw_html)
    
    chapter_suffix = page_title.split("/", 1)[1] if "/" in page_title else page_title
    chapter_num = None
    for idx, name in enumerate(CHAPTER_ORDER, 1):
        if name in chapter_suffix:
            chapter_num = idx
            break
            
    b_title = book_title or (page_title.split("/", 1)[0] if "/" in page_title else page_title)
    
    return {
        "book_title": b_title,
        "author": author,
        "page_title": page_title,
        "chapter_name": chapter_suffix,
        "chapter_num": chapter_num,
        "source_url": BASE_URL + urllib.parse.quote(page_title.replace(" ", "_")),
        "text": clean_text,
        "char_count": len(clean_text),
        "word_count": len(clean_text.split())
    }

def crawl_and_save_book(
    book_title_or_url: str,
    output_base_dir: str = "data/books",
    max_chapters: int = 50,
    progress_callback: Optional[Callable[[str, float], None]] = None
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], str]:
    """
    Crawls any book from bn.wikisource.org, saves to data/books/<slug>/,
    and returns (metadata, chapters_list, slug).
    """
    norm_title = normalize_book_title(book_title_or_url)
    slug = make_slug(norm_title)
    book_dir = os.path.join(output_base_dir, slug)
    os.makedirs(book_dir, exist_ok=True)
    
    if progress_callback:
        progress_callback(f"উইকিসংকলনে '{norm_title}' অনুসন্ধান করা হচ্ছে...", 0.1)
        
    subpages = get_chapter_subpages(norm_title)
    if not subpages:
        raise ValueError(f"'{norm_title}' গ্রন্থের কোনো পরিচ্ছেদ উইকিসংকলনে পাওয়া যায়নি।")
        
    if len(subpages) > max_chapters:
        subpages = subpages[:max_chapters]
        
    all_chapters = []
    total = len(subpages)
    
    for idx, page in enumerate(subpages, 1):
        pct = 0.1 + (0.6 * (idx / total))
        if progress_callback:
            progress_callback(f"পরিচ্ছেদ সংগ্রহ হচ্ছে ({idx}/{total}): {page.split('/')[-1]}", pct)
            
        chap = crawl_chapter(page, book_title=norm_title)
        if chap["word_count"] > 20:  # Skip empty stubs
            all_chapters.append(chap)
            
    if not all_chapters:
        raise ValueError(f"'{norm_title}' থেকে কোনো টেক্সট সংগ্রহ করা সম্ভব হয়নি।")
        
    # Save chapters.json
    chapters_path = os.path.join(book_dir, "chapters.json")
    with open(chapters_path, "w", encoding="utf-8") as f:
        json.dump(all_chapters, f, ensure_ascii=False, indent=2)
        
    # Save metadata.json
    total_words = sum(c["word_count"] for c in all_chapters)
    total_chars = sum(c["char_count"] for c in all_chapters)
    
    metadata = {
        "slug": slug,
        "book_title": norm_title,
        "source_url": BASE_URL + urllib.parse.quote(norm_title.replace(" ", "_")),
        "total_chapters": len(all_chapters),
        "total_words": total_words,
        "total_chars": total_chars,
        "chapters_path": chapters_path,
        "index_path": os.path.join(book_dir, "faiss_index"),
        "is_assignment_default": (norm_title == "চাঁদের পাহাড়")
    }
    
    meta_path = os.path.join(book_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        
    return metadata, all_chapters, slug

if __name__ == "__main__":
    # Test crawler on Chander Pahar
    m, chaps, s = crawl_and_save_book("চাঁদের পাহাড়")
    print(f"Crawled '{m['book_title']}': {len(chaps)} chapters saved to {s}")
