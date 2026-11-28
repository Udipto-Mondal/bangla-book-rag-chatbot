"""
Streamlit Web Application: Dynamic Bengali Knowledge Base RAG Chatbot
Supports crawling, indexing, and chatting with ANY Bengali prose book from bn.wikisource.org.
Pre-configured with 'চাঁদের পাহাড়' to fulfill all 100-mark assignment requirements.
"""

import os
import json
import streamlit as st
from dotenv import load_dotenv

# Page configuration
st.set_page_config(
    page_title="Bangla Book RAG Chatbot",
    page_icon="📖",
    layout="wide"
)

# Load environment variables
load_dotenv()

DATA_DIR = "data"
BOOKS_DIR = os.path.join(DATA_DIR, "books")
QUESTIONS_PATH = os.path.join(DATA_DIR, "test_questions.json")
EVAL_JSON_PATH = "evaluation_report.json"
MODEL_LOCAL_DIR = os.path.join(os.environ.get("USERPROFILE", ""), ".cache", "models", "paraphrase-multilingual-MiniLM-L12-v2")


def get_available_books():
    """Discover all indexed books in data/books/ plus assignment default."""
    books = {}
    # Ensure Chander Pahar is always registered as the primary assignment book
    books["chander_pahar"] = {
        "slug": "chander_pahar",
        "book_title": "চাঁদের পাহাড়",
        "author": "বিভূতিভূষণ বন্দ্যোপাধ্যায়",
        "source_url": "https://bn.wikisource.org/wiki/চাঁদের_পাহাড়",
        "index_path": os.path.join(DATA_DIR, "faiss_index"),
        "chapters_path": os.path.join(DATA_DIR, "chander_pahar_full.json"),
        "is_assignment_default": True
    }
    
    if os.path.exists(BOOKS_DIR):
        for item in os.listdir(BOOKS_DIR):
            meta_path = os.path.join(BOOKS_DIR, item, "metadata.json")
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        books[meta.get("slug", item)] = meta
                except Exception:
                    pass
    return books


@st.cache_resource(show_spinner="ভেক্টর ডাটাবেস লোড হচ্ছে...")
def load_cached_vector_store(index_dir: str):
    """Load FAISS vector store for a given book index directory."""
    from src.vector_store import load_faiss_vector_store, DEFAULT_EMBEDDING_MODEL
    model_target = MODEL_LOCAL_DIR if os.path.exists(MODEL_LOCAL_DIR) else DEFAULT_EMBEDDING_MODEL
    return load_faiss_vector_store(
        index_path=index_dir,
        embedding_model_name=model_target
    )


def load_book_chapters(chapters_path: str):
    """Load chapters from json path."""
    if os.path.exists(chapters_path):
        with open(chapters_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data
def load_test_questions():
    """Load benchmark test questions for assignment evaluation."""
    if os.path.exists(QUESTIONS_PATH):
        with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.header("⚙️ সেটিংস ও বই নির্বাচন")
    
    available_books = get_available_books()
    book_options = list(available_books.keys())
    
    # Active book selection
    if "active_book_slug" not in st.session_state:
        st.session_state.active_book_slug = "chander_pahar"
        
    current_index = 0
    if st.session_state.active_book_slug in book_options:
        current_index = book_options.index(st.session_state.active_book_slug)
        
    selected_slug = st.selectbox(
        "📖 সক্রিয় বই / টপিক (Active Book)",
        options=book_options,
        format_func=lambda s: f"{'⭐ ' if available_books[s].get('is_assignment_default') else '📚 '}{available_books[s]['book_title']}",
        index=current_index
    )
    
    if selected_slug != st.session_state.active_book_slug:
        st.session_state.active_book_slug = selected_slug
        st.session_state.messages = []
        st.rerun()
        
    active_book = available_books[st.session_state.active_book_slug]
    
    st.markdown(f"**বর্তমান বই:** {active_book['book_title']}")
    if active_book.get("source_url"):
        st.markdown(f"**উৎস:** [{active_book['book_title']}]({active_book['source_url']})")
        
    st.divider()
    
    # Ingest New Book Expander
    with st.expander("➕ যেকোনো নতুন বই বা টপিক যুক্ত করুন"):
        st.write("উইকিসংকলন ([bn.wikisource.org](https://bn.wikisource.org)) থেকে যেকোনো বইয়ের নাম বা সম্পূর্ণ URL লিখুন:")
        new_book_input = st.text_input(
            "বইয়ের নাম বা URL",
            placeholder="উদা: আনন্দমঠ (১৮৮৩) বা চরিত্রহীন",
            key="input_new_book"
        )
        if st.button("🚀 ক্রল ও ভেক্টর ইনডেক্স করুন", use_container_width=True):
            if not new_book_input.strip():
                st.warning("অনুগ্রহ করে বইয়ের নাম বা উইকিসংকলন লিংক প্রদান করুন।")
            else:
                progress_bar = st.progress(0.0)
                status_text = st.empty()
                
                def update_progress(msg, pct):
                    status_text.text(msg)
                    progress_bar.progress(min(max(pct, 0.0), 1.0))
                    
                try:
                    from src.crawler import crawl_and_save_book
                    from src.indexer import index_book_from_chapters
                    
                    status_text.text("উইকিসংকলন সাবপেজ ক্রলিং শুরু হচ্ছে...")
                    meta, chapters, slug = crawl_and_save_book(
                        new_book_input.strip(),
                        output_base_dir=BOOKS_DIR,
                        progress_callback=update_progress
                    )
                    
                    status_text.text("ভেক্টর ইনডেক্স তৈরি হচ্ছে...")
                    index_book_from_chapters(
                        chapters=chapters,
                        index_output_dir=meta["index_path"],
                        progress_callback=update_progress
                    )
                    
                    st.success(f"'{meta['book_title']}' সফলভাবে ক্রল ও ভেক্টর ইনডেক্স করা হয়েছে ({meta['total_chapters']}টি পরিচ্ছেদ)!")
                    st.session_state.active_book_slug = slug
                    st.session_state.messages = []
                    st.rerun()
                except Exception as e:
                    st.error(f"ইনজেস্ট করতে সমস্যা হয়েছে: {str(e)}")
                    
    st.divider()
    
    # LLM Settings
    st.subheader("🤖 LLM ইঞ্জিন")
    llm_choice = st.selectbox(
        "LLM Provider",
        options=["auto", "gemini", "groq", "openai", "fallback"],
        format_func=lambda x: {
            "auto": "Auto-Detect (.env)",
            "gemini": "Google Gemini",
            "groq": "Groq (Llama 3.3)",
            "openai": "OpenAI (GPT-4o-mini)",
            "fallback": "Local Extractive Mode"
        }[x],
        index=0
    )
    
    api_key_input = st.text_input(
        "API Key (ঐচ্ছিক)",
        type="password",
        help="খালি রাখলে .env ফাইল থেকে স্বয়ংক্রিয়ভাবে লোড হবে।"
    )
    
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=5, step=1)
    
    st.divider()
    if st.button("চ্যাট হিস্ট্রি মুছুন", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ----------------- MAIN TITLE -----------------
active_book = available_books[st.session_state.active_book_slug]
st.title(f"📖 {active_book['book_title']} — Knowledge Base Chatbot")
st.caption(f"উইকিসংকলন (bn.wikisource.org) থেকে সংগৃহীত '{active_book['book_title']}' গ্রন্থের উপর পরিচালিত RAG চ্যাটবট। প্রতিটি উত্তরের সাথে পরিচ্ছেদের সাইটেশন প্রদান করা হয়।")

# Tabs
tab_chat, tab_questions, tab_eval, tab_book = st.tabs([
    "💬 চ্যাটবট (Chatbot)",
    "📋 ১০টি টেস্ট প্রশ্ন (Assignment Benchmark)",
    "🏆 মূল্যায়ন ও হিট-রেট (Evaluation Bonus)",
    "📚 বইয়ের পরিচ্ছেদ সূচি (Book Overview)"
])

# Initialize session messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------- TAB 1: CHATBOT -----------------
with tab_chat:
    # If active book is Chander Pahar, show quick questions
    if active_book.get("slug") == "chander_pahar":
        test_questions = load_test_questions()
        if test_questions:
            with st.expander("📌 টেস্ট প্রশ্ন নির্বাচন করে সরাসরি পরীক্ষা করুন"):
                q_list = [f"Q{q['id']}: {q['question']}" for q in test_questions]
                selected_idx = st.selectbox("প্রশ্ন সিলেক্ট করুন:", range(len(q_list)), format_func=lambda i: q_list[i])
                if st.button("এই প্রশ্নটি পাঠান"):
                    st.session_state.preset_prompt = test_questions[selected_idx]["question"]
                    st.rerun()

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                c_links = " | ".join([
                    f"[📖 {c['chapter_name']}]({c['source_url']})"
                    for c in msg["citations"]
                ])
                st.markdown(f"**উদ্ধৃত পরিচ্ছেদ:** {c_links}")
                
            if msg.get("retrieved_chunks"):
                with st.expander("উদ্ধারকৃত প্রাসঙ্গিক অংশ (Retrieved Chunks)"):
                    for idx, ch in enumerate(msg["retrieved_chunks"], 1):
                        st.markdown(f"**খণ্ড {idx} — {ch['metadata'].get('chapter_name', '')}** (স্কোর: `{ch['score']:.4f}`)")
                        st.markdown(f"> {ch['content']}")
                        st.divider()

    # Chat input
    user_query = st.chat_input(f"'{active_book['book_title']}' সম্পর্কে প্রশ্ন করুন...")
    
    if "preset_prompt" in st.session_state and st.session_state.preset_prompt:
        user_query = st.session_state.preset_prompt
        del st.session_state.preset_prompt

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("অনুসন্ধান ও উত্তর তৈরি হচ্ছে..."):
                try:
                    import importlib
                    import src.rag_pipeline
                    importlib.reload(src.rag_pipeline)
                    try:
                        from src.rag_pipeline import BengaliBookRAG as RAGEngine, get_llm
                    except ImportError:
                        from src.rag_pipeline import ChanderPaharRAG as RAGEngine, get_llm
                    
                    index_dir = active_book["index_path"]
                    if not os.path.exists(index_dir):
                        st.error(f"ভেক্টর ইনডেক্স পাওয়া যায়নি ({index_dir})! অনুগ্রহ করে ইনডেক্সিং সম্পন্ন করুন।")
                        st.stop()
                        
                    vector_store = load_cached_vector_store(index_dir)
                    
                    llm = get_llm(
                        provider=llm_choice,
                        api_key=api_key_input if api_key_input.strip() else None
                    )
                    
                    rag = RAGEngine(
                        vector_store=vector_store,
                        llm=llm,
                        book_title=active_book["book_title"]
                    )
                    result = rag.answer(user_query, top_k=top_k)
                    
                    st.markdown(result["answer"])
                    
                    if result["citations"]:
                        c_links = " | ".join([
                            f"[📖 {c['chapter_name']}]({c['source_url']})"
                            for c in result["citations"]
                        ])
                        st.markdown(f"**উদ্ধৃত পরিচ্ছেদ:** {c_links}")
                        
                    with st.expander("উদ্ধারকৃত প্রাসঙ্গিক অংশ (Retrieved Chunks)"):
                        for idx, ch in enumerate(result["retrieved_documents"], 1):
                            st.markdown(f"**খণ্ড {idx} — {ch['metadata'].get('chapter_name', '')}** (স্কোর: `{ch['score']:.4f}`)")
                            st.markdown(f"> {ch['content']}")
                            st.divider()

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "citations": result["citations"],
                        "retrieved_chunks": result["retrieved_documents"]
                    })
                    
                except Exception as e:
                    st.error(f"ত্রুটি: {str(e)}")


# ----------------- TAB 2: 10 TEST QUESTIONS -----------------
with tab_questions:
    st.subheader("📋 নির্ধারিত ১০টি টেস্ট প্রশ্ন ও প্রত্যাশিত উত্তর (Assignment Benchmark)")
    st.write("অ্যাসাইনমেন্টের মূল্যায়নের জন্য নির্ধারিত ১০টি টেস্ট প্রশ্ন ('চাঁদের পাহাড়' উপন্যাসের উপর গ্রাউন্ড ট্রুথ ও নো-হ্যালুসিনেশন কন্ট্রোল):")
    
    questions = load_test_questions()
    for q in questions:
        is_oob = q.get("type") == "out_of_book_negative_control"
        tag = "[বহির্ভূত প্রশ্ন - নেগেটিভ কন্ট্রোল]" if is_oob else "[উপন্যাসের তথ্য]"
        with st.container(border=True):
            st.markdown(f"**Q{q['id']} {tag}**: {q['question']}")
            st.markdown(f"- **প্রত্যাশিত পরিচ্ছেদ:** `{q['expected_chapter']}`")
            st.markdown(f"- **প্রত্যাশিত উত্তর:** {q['expected_answer']}")


# ----------------- TAB 3: EVALUATION & HIT-RATE -----------------
with tab_eval:
    st.subheader("🏆 বোনাস (+১০): দুটি চাঙ্কিং কৌশলের হিট-রেট তুলনা")
    st.write("উপন্যাসের উপর দুটি ভিন্ন চাঙ্কিং কৌশলের রিট্রিভাল কার্যকারিতা তুলনা করা হয়েছে:")
    
    if os.path.exists(EVAL_JSON_PATH):
        with open(EVAL_JSON_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            
        col1, col2 = st.columns(2)
        for i, res in enumerate(eval_data):
            target_col = col1 if i == 0 else col2
            with target_col:
                with st.container(border=True):
                    st.markdown(f"### {res['name']}")
                    st.write(f"**চাঙ্ক সাইজ:** {res['chunk_size']} অক্ষর | **ওভারল্যাপ:** {res['chunk_overlap']} অক্ষর")
                    st.write(f"**মোট খণ্ড:** {res['total_chunks']} টি")
                    m = res["metrics"]
                    c1, c2 = st.columns(2)
                    c1.metric("Hit-Rate @ 1", f"{m.get('Hit_Rate@1', 0)*100:.1f}%")
                    c2.metric("Hit-Rate @ 3", f"{m.get('Hit_Rate@3', 0)*100:.1f}%")
                    c3, c4 = st.columns(2)
                    c3.metric("Hit-Rate @ 5", f"{m.get('Hit_Rate@5', 0)*100:.1f}%")
                    c4.metric("MRR", f"{m.get('MRR', 0):.3f}")
    else:
        st.info("হিট-রেট মূল্যায়ন দেখতে `python src/evaluator.py` রান করুন।")


# ----------------- TAB 4: BOOK OVERVIEW -----------------
with tab_book:
    st.subheader(f"📚 '{active_book['book_title']}' পরিচ্ছেদ তালিকা ও পরিসংখ্যান")
    chapters_meta = load_book_chapters(active_book.get("chapters_path", ""))
    if chapters_meta:
        total_chaps = len(chapters_meta)
        total_w = sum(c.get("word_count", 0) for c in chapters_meta)
        total_c = sum(c.get("char_count", 0) for c in chapters_meta)
        
        m1, m2, m3 = st.columns(3)
        m1.metric("মোট পরিচ্ছেদ", f"{total_chaps} টি")
        m2.metric("মোট শব্দ", f"{total_w:,}")
        m3.metric("মোট অক্ষর", f"{total_c:,}")
        
        st.divider()
        chap_table = [
            {
                "ক্রম": c.get("chapter_num", "-"),
                "পরিচ্ছেদ": c.get("chapter_name", ""),
                "শব্দ সংখ্যা": c.get("word_count", 0),
                "লিংক": c.get("source_url", "")
            }
            for c in chapters_meta
        ]
        st.dataframe(chap_table, use_container_width=True)
    else:
        st.info("এই বইটির পরিচ্ছেদ তথ্য পাওয়া যায়নি।")
