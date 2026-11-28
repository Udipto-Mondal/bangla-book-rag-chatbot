"""
Streamlit Web Application: Bengali Knowledge Base Chatbot (RAG Pipeline)
Assignment Implementation for 'চাঁদের পাহাড়' (Bibhutibhushan Bandyopadhyay) from bn.wikisource.org

Fulfills all requirements:
 - Crawled 15 subpages of 'চাঁদের পাহাড়'
 - Bengali punctuation-aware text chunking
 - Multilingual sentence embeddings (paraphrase-multilingual-MiniLM-L12-v2)
 - FAISS Vector Store
 - LangChain Retriever + LLM
 - Strict chapter citation and anti-hallucination refusal
 - 10 Test questions with expected answers
 - Bonus Hit-Rate evaluation comparison
"""

import os
import json
import streamlit as st
from dotenv import load_dotenv

# Page configuration
st.set_page_config(
    page_title="Bangla Book RAG Chatbot — চাঁদের পাহাড়",
    page_icon="📖",
    layout="wide"
)

# Load environment variables
load_dotenv()

DATA_DIR = "data"
INDEX_PATH = os.path.join(DATA_DIR, "faiss_index")
JSON_PATH = os.path.join(DATA_DIR, "chander_pahar_full.json")
QUESTIONS_PATH = os.path.join(DATA_DIR, "test_questions.json")
EVAL_JSON_PATH = "evaluation_report.json"
MODEL_LOCAL_DIR = os.path.join(os.environ.get("USERPROFILE", ""), ".cache", "models", "paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_resource(show_spinner="ভেক্টর ডাটাবেস লোড হচ্ছে...")
def load_rag_pipeline(embedding_model_path_or_name: str, index_dir: str):
    """Load FAISS vector store and embedding model."""
    from src.vector_store import load_faiss_vector_store
    model_target = MODEL_LOCAL_DIR if os.path.exists(MODEL_LOCAL_DIR) else embedding_model_path_or_name
    return load_faiss_vector_store(
        index_path=index_dir,
        embedding_model_name=model_target
    )


@st.cache_data
def load_book_metadata():
    """Load scraped chapters metadata."""
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@st.cache_data
def load_test_questions():
    """Load benchmark test questions."""
    if os.path.exists(QUESTIONS_PATH):
        with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.header("⚙️ সেটিংস (Settings)")
    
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
    
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=4, step=1)
    
    st.divider()
    st.markdown("**বই:** চাঁদের পাহাড়  \n**লেখক:** বিভূতিভূষণ বন্দ্যোপাধ্যায়  \n**উৎস:** [bn.wikisource.org](https://bn.wikisource.org/wiki/চাঁদের_পাহাড়)")
    st.markdown("**মডেল:** `paraphrase-multilingual-MiniLM-L12-v2`  \n**ভেক্টর ডিবি:** FAISS")
    
    st.divider()
    if st.button("চ্যাট ক্লিয়ার করুন", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ----------------- MAIN TITLE -----------------
st.title("📖 চাঁদের পাহাড় — Knowledge Base Chatbot")
st.caption("উইকিসংকলন থেকে সংগৃহীত 'চাঁদের পাহাড়' উপন্যাসের সম্পূর্ণ ১৫টি পরিচ্ছেদের উপর তৈরি RAG চ্যাটবট। প্রতিটি উত্তরের সাথে পরিচ্ছেদের সাইটেশন প্রদান করা হয়।")

# Tabs
tab_chat, tab_questions, tab_eval, tab_book = st.tabs([
    "💬 চ্যাটবট (Chatbot)",
    "📋 ১০টি টেস্ট প্রশ্ন (10 Test Questions)",
    "🏆 মূল্যায়ন ও হিট-রেট (Evaluation Bonus)",
    "📚 বইয়ের পরিচ্ছেদ সূচি (Book Overview)"
])

# Initialize session messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------- TAB 1: CHATBOT -----------------
with tab_chat:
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
    user_query = st.chat_input("উপন্যাস সম্পর্কে প্রশ্ন করুন...")
    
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
                    from src.vector_store import load_faiss_vector_store
                    from src.rag_pipeline import ChanderPaharRAG, get_llm
                    
                    if not os.path.exists(INDEX_PATH):
                        st.error("ভেক্টর ইনডেক্স পাওয়া যায়নি! অনুগ্রহ করে টার্মিনালে ইনডেক্সিং তৈরি করুন।")
                        st.stop()
                        
                    vector_store = load_rag_pipeline(
                        embedding_model_path_or_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                        index_dir=INDEX_PATH
                    )
                    
                    llm = get_llm(
                        provider=llm_choice,
                        api_key=api_key_input if api_key_input.strip() else None
                    )
                    
                    rag = ChanderPaharRAG(vector_store=vector_store, llm=llm)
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
    st.subheader("📋 নির্ধারিত ১০টি টেস্ট প্রশ্ন ও প্রত্যাশিত উত্তর")
    st.write("অ্যাসাইনমেন্টের নির্দেশনা অনুযায়ী উপন্যাসের বিভিন্ন পর্যায় থেকে ৯টি তথ্যভিত্তিক প্রশ্ন এবং ১টি উপন্যাসের বহির্ভূত প্রশ্ন (নেগেটিভ কন্ট্রোল):")
    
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
    st.subheader("📚 'চাঁদের পাহাড়' উপন্যাসের পরিচ্ছেদ তালিকা")
    chapters_meta = load_book_metadata()
    if chapters_meta:
        total_chaps = len(chapters_meta)
        total_w = sum(c.get("word_count", 0) for c in chapters_meta)
        
        m1, m2, m3 = st.columns(3)
        m1.metric("মোট পরিচ্ছেদ", f"{total_chaps} টি")
        m2.metric("মোট শব্দ", f"{total_w:,}")
        m3.metric("উৎস", "bn.wikisource.org")
        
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
