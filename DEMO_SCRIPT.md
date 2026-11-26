# 🎥 3–5 Minute Demo Video Script & Recording Guide
## Assignment: Knowledge Base Chatbot with Vector DB (Bengali Wikisource — চাঁদের পাহাড়)

This guide provides a comprehensive, step-by-step presentation script designed for recording the **3 to 5-minute project demonstration video** required for the assignment evaluation (100 Marks).

---

## 📋 Quick Setup Before Recording

1. **Resolution**: 1080p (1920x1080) at 30 or 60 fps.
2. **Tools**: OBS Studio, Loom, or Windows Game Bar (`Win + G`).
3. **Audio**: Quiet room, clean microphone input.
4. **Browser Setup**:
   - Tab 1: [Bengali Wikisource - চাঁদের পাহাড়](https://bn.wikisource.org/wiki/চাঁদের_পাহাড়)
   - Tab 2: Streamlit Local Web App (`http://localhost:8501`)
   - Terminal: VS Code / PowerShell split screen showing crawler, indexer, and evaluation.

---

## ⏱️ Video Timeline (Target: 3 min 45 sec – 4 min 30 sec)

| Time | Phase | Focus |
|---|---|---|
| **0:00 – 0:45** | **Introduction & Architecture** | Project overview, Book selection (*চাঁদের পাহাড়*), bn.wikisource crawling, Multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), and FAISS vector database. |
| **0:45 – 1:30** | **Pipeline Execution** | Show terminal running crawler (15 chapter subpages), indexer (sentence chunking), and vector storage. |
| **1:30 – 3:30** | **Live Chatbot Demo (5 Questions)** | Demonstrate 5 questions live, showing exact chapter citations, context retrieval expander, and 1 out-of-book refusal. |
| **3:30 – 4:15** | **Bonus (+10 Marks) Evaluation** | Walk through the Hit-Rate comparison table comparing Strategy A (600/100) vs Strategy B (300/50). |
| **4:15 – 4:30** | **Conclusion** | Summary of deliverables, GitHub repo, and sign-off. |

---

## 🎙️ Spoken Script & Actions

### 1. Introduction (0:00 – 0:45)
- **Visual**: Show the Bengali Wikisource page for *চাঁদের পাহাড়*, then switch to the Streamlit App interface.
- **Spoken (Bangla/English)**:
  > *"Hello everyone and respected instructor! Welcome to the demonstration of my Knowledge Base Chatbot built with a Vector DB and LangChain RAG pipeline.*  
  > *For this assignment, I picked the classic Bengali adventure novel **'চাঁদের পাহাড়' (Chander Pahar)** by Bibhutibhushan Bandyopadhyay from Bengali Wikisource (`bn.wikisource.org`).*  
  > *Because standard English embeddings fail on Bengali morphology and punctuation, I implemented a multilingual embedding model — `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` — paired with a FAISS vector index and a custom Bengali sentence-aware text splitter that respects Bengali dā̃ṛi (`।`) punctuation.*  
  > *Let's see the ingestion and pipeline in action."*

---

### 2. Pipeline Architecture & Ingestion (0:45 – 1:30)
- **Visual**: Switch to terminal. Show `src/crawler.py` and `src/indexer.py`.
- **Spoken**:
  > *"Here is our crawler script `src/crawler.py`. Rather than scraping just the landing page, it queries the MediaWiki API to dynamically crawl all 15 chapter subpages — from প্রথম পরিচ্ছেদ up to চতুর্দশ পরিচ্ছেদ and the পরিশিষ্ট.*  
  > *It cleans navigation templates, footers, and HTML tables, extracting 27,408 clean Bengali words.*  
  > *Next, our chunker splits the text with a 600-character window and 100-character overlap using Bengali sentence boundaries. Each chunk is indexed with full metadata — chapter name, chapter number, and Wikisource source URL — into a local FAISS vector store."*

---

### 3. Live Demo of 5 Questions (1:30 – 3:30)
- **Visual**: Switch to the Streamlit chat interface.

#### 🔹 Question 1: Early Book Fact (Protagonist & Background)
- **Query entered**:  
  `শঙ্করের বাড়ি কোন গ্রামে ছিল এবং সে পরীক্ষায় কী পাস করেছিল?`
- **Showcase**:
  - LLM Answer: Shankar's village was Pateshwari (পাটেশ্বরী) and he passed F.A. (এফ. এ.).
  - **Citation Badge**: Points to `📖 প্রথম পরিচ্ছেদ`.
  - Click the **"উদ্ধারকৃত প্রাসঙ্গিক অনুচ্ছেদ"** expander to show chunk similarity score and text excerpt.
- **Spoken**:
  > *"Question 1 asks about Shankar's native village and academic qualification. The bot correctly retrieves chunk from 'প্রথম পরিচ্ছেদ' and identifies Pateshwari and F.A. examination with an accurate chapter citation badge."*

#### 🔹 Question 2: Meeting the Co-Adventurer
- **Query entered**:  
  `শঙ্কর কার জীবন বাঁচিয়েছিল এবং রেললাইনের ধারে তাঁকে কী অবস্থায় পেয়েছিল?`
- **Showcase**:
  - LLM Answer: Shankar saved Diego Alvarez (ডিয়েগো আলভারেজ) who was found unconscious and near death from dehydration by the railway tracks.
  - **Citation Badge**: Points to `📖 চতুর্থ পরিচ্ছেদ`.
- **Spoken**:
  > *"Question 2 asks about the turning point where Shankar meets Diego Alvarez. The bot retrieves the event from 'চতুর্থ পরিচ্ছেদ' and accurately cites it."*

#### 🔹 Question 3: The Mystery Creature & Jim Carter
- **Query entered**:  
  `জিম কার্টার কে ছিলেন এবং তিনি কীভাবে মৃত্যুবরণ করেছিলেন?`
- **Showcase**:
  - LLM Answer: Jim Carter was Diego Alvarez's companion searching for yellow diamonds in Richtersveldt, killed in his tent at night by the mysterious creature Bunyip.
  - **Citation Badge**: Points to `📖 পঞ্চম পরিচ্ছেদ`.
- **Spoken**:
  > *"Question 3 is about Jim Carter's tragic death. The RAG pipeline cites 'পঞ্চম পরিচ্ছেদ' with exact details about the Richtersveldt expedition and the tent attack."*

#### 🔹 Question 4: Climax & Survival in the Desert
- **Query entered**:  
  `কালাহারি মরুভূমির ভয়ানক তৃষ্ণার হাত থেকে শঙ্কর কীভাবে শেষ পর্যন্ত রক্ষা পেয়েছিল?`
- **Showcase**:
  - LLM Answer: Shankar was rescued by an Italian team of surveyors and scientists in the Kalahari desert.
  - **Citation Badge**: Points to `📖 চতুর্দশ পরিচ্ছেদ`.
- **Spoken**:
  > *"Question 4 tests the book's resolution in 'চতুর্দশ পরিচ্ছেদ'. The bot answers how Italian surveyors rescued Shankar from death in the Kalahari."*

#### 🔹 Question 5: STRICT OUT-OF-BOOK NEGATIVE CONTROL (Anti-Hallucination)
- **Query entered**:  
  `চাঁদের পাহাড় উপন্যাসে রবীন্দ্রনাথ ঠাকুর বা মঙ্গল গ্রহের মহাকাশ অভিযান সম্পর্কে কী বলা হয়েছে?`
- **Showcase**:
  - LLM Answer:  
    `এই প্রশ্নের উত্তর 'চাঁদের পাহাড়' উপন্যাসে পাওয়া যায়নি। উপন্যাসটি আফ্রিকার অ্যাডভেঞ্চার কাহিনি এবং এতে রবীন্দ্রনাথ ঠাকুর বা মঙ্গল গ্রহের অভিযানের কোনো উল্লেখ নেই।`
- **Spoken (Emphasize this!)**:
  > *"Now for the crucial test: Question 5 is an **out-of-book question** about Rabindranath Tagore and Martian spacecraft. As required by the assignment rules, our bot strictly refuses to hallucinate: it states clearly in Bengali that this information does not exist in the novel 'চাঁদের পাহাড়'."*

---

### 4. Bonus (+10 Marks): Hit-Rate & Chunking Strategy Benchmark (3:30 – 4:15)
- **Visual**: Switch to Tab 2: "📊 ১০টি টেস্ট প্রশ্ন ও মূল্যায়ন (Benchmark & Bonus)".
- **Spoken**:
  > *"To achieve the **Bonus +10 marks**, I implemented an automated evaluation module in `src/evaluator.py`. It benchmarks two different chunking strategies against our 10 curated test questions:*
  > *1. **Strategy A (Bengali Standard)**: 600 characters with 100 overlap, respecting Bengali punctuation delimiters.*
  > *2. **Strategy B (Bengali Fine-Grained)**: 300 characters with 50 overlap.*
  > *As shown in the table, Strategy A achieves higher Hit-Rate@3 and MRR because narrative context in classic Bengali novels benefits from keeping multi-sentence descriptions intact."*

---

### 5. Conclusion (4:15 – 4:30)
- **Visual**: Show the GitHub repository structure and `README.md`.
- **Spoken**:
  > *"All source code, crawl data, test questions JSON, evaluation reports, and setup instructions are cleanly documented in the GitHub repository and README. Thank you for your time!"*
