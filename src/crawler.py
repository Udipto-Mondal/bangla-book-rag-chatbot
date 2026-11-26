"""
Bengali Wikisource Book Crawler for Chander Pahar (চাঁদের পাহাড়)
Author: Bibhutibhushan Bandyopadhyay (বিভূতিভূষণ বন্দ্যোপাধ্যায়)
Source: https://bn.wikisource.org/wiki/চাঁদের_পাহাড়
"""

import json
import os
import re
import urllib.parse
import requests
from bs4 import BeautifulSoup

WIKISOURCE_API = "https://bn.wikisource.org/w/api.php"
BOOK_TITLE = "চাঁদের পাহাড়"
AUTHOR = "বিভূতিভূষণ বন্দ্যোপাধ্যায়"
BASE_URL = "https://bn.wikisource.org/wiki/"
USER_AGENT = "BanglaBookRAG/1.0 (Educational RAG Assignment; bangla_rag@example.edu)"

# Canonical ordering of chapters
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
    "পরিশিষ্ট"
]

def get_chapter_subpages(book_title=BOOK_TITLE):
    """Fetch all chapter subpages from bn.wikisource.org via MediaWiki API."""
    params = {
        "action": "parse",
        "page": book_title,
        "prop": "links",
        "format": "json"
    }
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(WIKISOURCE_API, params=params, headers=headers, timeout=20)
    response.raise_for_status()
    data = response.json()
    
    links = data.get("parse", {}).get("links", [])
    prefix = f"{book_title}/"
    subpages = [l["*"] for l in links if l["*"].startswith(prefix)]
    
    # Sort according to canonical chapter order
    def sort_key(page_title):
        chap_name = page_title.replace(prefix, "").strip()
        for idx, ordered_name in enumerate(CHAPTER_ORDER):
            if ordered_name in chap_name:
                return idx
        return 999
        
    subpages.sort(key=sort_key)
    return subpages

def clean_wikisource_html(raw_html):
    """Extract clean prose text from Wikisource page HTML."""
    soup = BeautifulSoup(raw_html, "html.parser")
    
    # Remove metadata, navigation bars, headers, footers, export boxes, scripts, styles
    unwanted_selectors = [
        "script", "style", "table", "div.ws-noexport", "div.noprint",
        "div.headerContainer", "div.footertemplate", "div.navigation",
        "span.mw-editsection", ".mw-jump-link", "div.licenseContainer"
    ]
    for tag in soup.select(", ".join(unwanted_selectors)):
        tag.decompose()
        
    # Find the main parser output
    main_body = soup.find("div", class_="mw-parser-output") or soup
    
    # Extract paragraphs and block elements
    paragraphs = []
    for elem in main_body.find_all(["p", "div"]):
        # Skip nested div if already processing paragraphs
        if elem.name == "div" and elem.find("p"):
            continue
        text = elem.get_text(separator=" ", strip=True)
        if text and len(text) > 10:  # Skip tiny fragments or page number labels
            # Clean unwanted artifacts like "[১]", footnote references, multiple spaces
            text = re.sub(r"\[\d+\]", "", text)
            text = re.sub(r"\s+", " ", text).strip()
            paragraphs.append(text)
            
    full_text = "\n\n".join(paragraphs)
    return full_text

def crawl_chapter(page_title):
    """Fetch and parse one chapter subpage."""
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json"
    }
    headers = {"User-Agent": USER_AGENT}
    response = requests.get(WIKISOURCE_API, params=params, headers=headers, timeout=20)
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
            
    return {
        "book_title": BOOK_TITLE,
        "author": AUTHOR,
        "page_title": page_title,
        "chapter_name": chapter_suffix,
        "chapter_num": chapter_num,
        "source_url": BASE_URL + urllib.parse.quote(page_title.replace(" ", "_")),
        "text": clean_text,
        "char_count": len(clean_text),
        "word_count": len(clean_text.split())
    }

def ingest_full_book(output_dir="data"):
    """Crawl all chapters and save to data directory."""
    os.makedirs(output_dir, exist_ok=True)
    chapters_dir = os.path.join(output_dir, "chapters")
    os.makedirs(chapters_dir, exist_ok=True)
    
    print(f"Fetching subpages for '{BOOK_TITLE}'...")
    subpages = get_chapter_subpages(BOOK_TITLE)
    print(f"Discovered {len(subpages)} subpages.")
    
    all_chapters = []
    for idx, page in enumerate(subpages, 1):
        print(f"[{idx}/{len(subpages)}] Crawling: {page} ...")
        chapter_data = crawl_chapter(page)
        all_chapters.append(chapter_data)
        
        # Save individual chapter text
        safe_filename = f"chapter_{idx:02d}_{chapter_data['chapter_name'].replace(' ', '_')}.txt"
        with open(os.path.join(chapters_dir, safe_filename), "w", encoding="utf-8") as f:
            f.write(f"বই: {chapter_data['book_title']}\n")
            f.write(f"লেখক: {chapter_data['author']}\n")
            f.write(f"অধ্যায়: {chapter_data['chapter_name']}\n")
            f.write(f"উৎস: {chapter_data['source_url']}\n\n")
            f.write(chapter_data["text"])
            
    # Save combined JSON
    json_path = os.path.join(output_dir, "chander_pahar_full.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_chapters, f, ensure_ascii=False, indent=2)
        
    total_words = sum(c["word_count"] for c in all_chapters)
    total_chars = sum(c["char_count"] for c in all_chapters)
    print(f"\nIngestion Complete!")
    print(f"Total Chapters: {len(all_chapters)}")
    print(f"Total Words: {total_words:,}")
    print(f"Total Characters: {total_chars:,}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved Chapter TXTs: {chapters_dir}")
    return all_chapters

if __name__ == "__main__":
    ingest_full_book()
