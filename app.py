"""
Professional Streamlit Web Application:
Bengali Wikisource Knowledge Base AI (বাংলা উইকিসংকলন নলেজ বেস প্ল্যাটফর্ম)
Features:
 - Multi-topic & Book Knowledge Base Selector
 - LangChain RAG Pipeline with FAISS Vector Store
 - Multilingual SentenceTransformers Embeddings
 - Strict Chapter / Section Citations with Wikisource Deep-Links
 - Anti-Hallucination Guardrails
 - Multi-LLM Engine Support (Gemini, Groq, OpenAI, Extractive Local)
 - Sleek Prompt Chips & 10 Benchmark Test Questions Launcher
 - Bonus Hit-Rate & Retrieval Evaluation Metrics Viewer
 - Comprehensive Book Overview & Chapter Analytics
"""

import os
import json
import streamlit as st
from dotenv import load_dotenv

# Set page configuration with professional branding
st.set_page_config(
    page_title="উইকিসংকলন নলেজ হাব — Bengali Knowledge Base AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()

# App paths
DATA_DIR = "data"
INDEX_PATH = os.path.join(DATA_DIR, "faiss_index")
JSON_PATH = os.path.join(DATA_DIR, "chander_pahar_full.json")
QUESTIONS_PATH = os.path.join(DATA_DIR, "test_questions.json")
REPORT_PATH = "evaluation_report.md"
EVAL_JSON_PATH = "evaluation_report.json"
MODEL_LOCAL_DIR = os.path.join(os.environ.get("USERPROFILE", ""), ".cache", "models", "paraphrase-multilingual-MiniLM-L12-v2")

# Inject Custom Professional CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', 'Hind Siliguri', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Hero Banner styling */
    .hero-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.4) 0%, rgba(15, 23, 42, 0.6) 100%);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 22px 28px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
    }
    
    .hero-title {
        font-size: 26px;
        font-weight: 700;
        margin-bottom: 6px;
        letter-spacing: -0.02em;
    }
    
    .hero-subtitle {
        font-size: 14.5px;
        color: #94a3b8;
        line-height: 1.6;
        margin-bottom: 14px;
    }
    
    .topic-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 8px;
    }
    
    .status-badge-active {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 600;
    }
    
    /* Citation Tag styling */
    .citation-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(14, 165, 233, 0.12);
        color: #38bdf8;
        border: 1px solid rgba(14, 165, 233, 0.3);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 12.5px;
        font-weight: 500;
        text-decoration: none;
        transition: all 0.2s ease;
        margin: 3px 4px 3px 0;
    }
    
    .citation-badge:hover {
        background: rgba(14, 165, 233, 0.25);
        border-color: #38bdf8;
        color: #7dd3fc;
    }
    
    /* Button enhancements */
    .stButton > button {
        border-radius: 10px;
        font-weight: 500;
        font-size: 13.5px;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    
    .stButton > button:hover {
        border-color: #38bdf8;
        box-shadow: 0 2px 10px rgba(56, 189, 248, 0.15);
        transform: translateY(-1px);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 10px 18px;
        border-radius: 8px;
        font-weight: 500;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="ভেক্টর ডাটাবেস ও এম্বেডিং মডেল লোড হচ্ছে...")
def load_rag_pipeline(embedding_model_path_or_name: str, index_dir: str):
    """Cached loader for vector store and RAG pipeline."""
    from src.vector_store import load_faiss_vector_store
    
    # Check if local model directory exists
    model_target = MODEL_LOCAL_DIR if os.path.exists(MODEL_LOCAL_DIR) else embedding_model_path_or_name
    
    vector_store = load_faiss_vector_store(
        index_path=index_dir,
        embedding_model_name=model_target
    )
    return vector_store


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
    st.markdown("""
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:12px;">
        <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Wikisource-logo.svg/120px-Wikisource-logo.svg.png" width="46" style="border-radius:6px;" />
        <div>
            <div style="font-size:16px; font-weight:700;">উইকিসংকলন AI</div>
            <div style="font-size:11.5px; color:#94a3b8;">Knowledge Base Platform</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.caption("বাংলা উইকিসংকলন মাল্টিলিঙ্গুয়াল RAG অ্যাসাইনমেন্ট")
    st.markdown("---")
    
    st.subheader("🤖 LLM ইঞ্জিন কনফিগারেশন")
    llm_choice = st.selectbox(
        "LLM Provider",
        options=["auto", "gemini", "groq", "openai", "fallback"],
        format_func=lambda x: {
            "auto": "⚡ Auto-Detect Available API Key",
            "gemini": "✨ Google Gemini (Gemini-3 Flash)",
            "groq": "🚀 Groq (Llama 3.3 70B)",
            "openai": "🧠 OpenAI (GPT-4o-mini)",
            "fallback": "🛡️ Local Extractive Mode (No Key)"
        }[x],
        index=0
    )
    
    api_key_input = st.text_input(
        "API Key (ঐচ্ছিক / .env থেকে স্বয়ংক্রিয় লোড)",
        type="password",
        help="Gemini / Groq / OpenAI API key প্রদান করুন। খালি রাখলে .env ফাইল থেকে সরাসরি লোড করা হবে।"
    )
    
    st.markdown("---")
    st.subheader("⚙️ ভেক্টর রিট্রিভাল সেটিংস")
    top_k = st.slider("উদ্ধারকৃত খণ্ডের সংখ্যা (Top-K Chunks)", min_value=1, max_value=10, value=5, step=1)
    
    st.markdown("---")
    st.subheader("📊 সিস্টেম স্পেসিফিকেশন")
    st.markdown("""
    - **আর্কিটেকচার**: Modular LangChain RAG
    - **এম্বেডিং মডেল**: `paraphrase-multilingual-MiniLM-L12-v2`
    - **ভেক্টর ইনডেক্স**: FAISS (L2 & Cosine Normalized)
    - **চাঙ্কিং স্ট্র্যাটেজি**: বাংলা দাঁড়ি-সচেতন (৬০০ অক্ষর, ১০০ ওভারল্যাপ)
    - **সাইটেশন প্রোটোকল**: কঠোর পরিচ্ছেদ যাচাইকরণ ও নো-হ্যালুসিনেশন
    """)
    
    st.markdown("---")
    if st.button("🔄 চ্যাট মেমোরি রিসেট করুন (Clear Chat)", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ----------------- MAIN TOPIC & KNOWLEDGE BASE SELECTOR -----------------
# Hero Header
st.markdown("""
<div class="hero-container">
    <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px;">
        <div>
            <div class="hero-title">📚 জ্ঞানভাণ্ডার AI — বাংলা উইকিসংকলন নলেজ বেস প্ল্যাটফর্ম</div>
            <div class="hero-subtitle">
                উন্নত ভেক্টর ডাটাবেস ও মাল্টিলিঙ্গুয়াল RAG প্রযুক্তিতে পরিচালিত বাংলা সাহিত্য, ইতিহাস ও ধ্রুপদী গ্রন্থের ইন্টেলিজেন্ট নলেজ অ্যাসিস্ট্যান্ট।
            </div>
        </div>
    </div>
    <div>
        <span class="topic-pill">📂 বিষয়: বাংলা ক্লাসিক সাহিত্য ও রোমাঞ্চকর উপন্যাস</span>
        <span class="status-badge-active">🟢 নলেজ বেস সক্রিয় • ১৫টি পরিচ্ছেদ • ২৭,২৪৭ শব্দ • FAISS ইনডেক্স রেডি</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Interactive Topic & Book Selector Card
with st.container(border=True):
    col_domain, col_book = st.columns([1.2, 1.8])
    with col_domain:
        selected_domain = st.selectbox(
            "📂 জ্ঞানের ক্ষেত্র / ক্যাটাগরি নির্বাচন করুন (Topic Domain):",
            options=[
                "বাংলা ক্লাসিক সাহিত্য ও রোমাঞ্চকর উপন্যাস (Bengali Classic Literature & Adventure)",
                "ইতিহাস ও স্বাধীনতা সংগ্রাম দলিল (History & Documents — শীঘ্রই আসছে)",
                "দর্শন ও বিজ্ঞান প্রবন্ধ (Philosophy & Essays — শীঘ্রই আসছে)"
            ],
            index=0
        )
    with col_book:
        selected_book = st.selectbox(
            "📖 সংরক্ষিত বই / নলেজ বেস নির্বাচন করুন (Target Knowledge Base):",
            options=[
                "চাঁদের পাহাড় — বিভূতিভূষণ বন্দ্যোপাধ্যায় (সম্পূর্ণ ১৫টি পরিচ্ছেদ ইনডেক্সড)",
            ],
            index=0
        )

# Main Navigation Tabs
tab_chat, tab_benchmark, tab_book_info = st.tabs([
    "💬 নলেজ চ্যাট ইন্টারফেস (Interactive Chat)",
    "🎯 ১০টি টেস্ট প্রশ্ন ও মূল্যায়ন (Benchmark & Evaluation)",
    "📑 গ্রন্থ সূচিপত্র ও অ্যানালিটিক্স (Book Overview & Analytics)"
])

# Initialize session state for messages
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "নমস্কার! আমি **'চাঁদের পাহাড়'** নলেজ বেস অ্যাসিস্ট্যান্ট। বিভূতিভূষণ বন্দ্যোপাধ্যায়ের এই কালজয়ী রোমাঞ্চকর উপন্যাসের যেকোনো চরিত্র (শঙ্কর, ডিয়েগো আলভারেজ, জিম কার্টার), স্থান (রিখটার্সভেল্ড, মোম্বাসা), বুনিপ বা হলুদ হীরার অভিযান নিয়ে প্রশ্ন করতে পারেন। আমি বইয়ের সুনির্দিষ্ট পরিচ্ছেদ উদ্ধৃত করে সত্যনিষ্ঠ উত্তর প্রদান করব।",
            "citations": []
        }
    ]

# ----------------- TAB 1: CHAT -----------------
with tab_chat:
    test_questions = load_test_questions()
    
    # Sleek Prompt Chips for Fast Testing
    st.markdown("##### ⚡ দ্রুত অনুসন্ধানের নমুনা প্রশ্নসমূহ (Quick Prompt Chips)")
    chip_col1, chip_col2, chip_col3 = st.columns(3)
    with chip_col1:
        if st.button("🚂 শঙ্কর কীভাবে আফ্রিকায় চাকরি পেল?", key="btn_chip_1", use_container_width=True):
            st.session_state.preset_prompt = "শঙ্কর কীভাবে আফ্রিকার ইউগান্ডা রেলওয়েতে চাকরি পেয়েছিল?"
            st.rerun()
    with chip_col2:
        if st.button("💎 হলুদ হীরা ও আলভারেজের কাহিনী কী?", key="btn_chip_2", use_container_width=True):
            st.session_state.preset_prompt = "ডিয়েগো আলভারেজের সাথে শঙ্করের প্রথম পরিচয় কোথায় ঘটে এবং সে শঙ্করকে কীসের সন্ধান দিয়েছিল?"
            st.rerun()
    with chip_col3:
        if st.button("⚠️ রবীন্দ্রনাথ কি চাঁদের পাহাড়ে গিয়েছিলেন?", key="btn_chip_3", use_container_width=True):
            st.session_state.preset_prompt = "রবীন্দ্রনাথ ঠাকুর কি শঙ্করের সাথে চাঁদের পাহাড়ের অভিযানে গিয়েছিলেন?"
            st.rerun()

    # Dropdown for the rest of the 10 assignment questions
    with st.expander("📋 নির্ধারিত ১০টি টেস্ট প্রশ্ন থেকে বেছে নিন (Assignment Benchmark Questions)"):
        q_options = [f"Q{q['id']} ({q.get('type', 'factual')}): {q['question']}" for q in test_questions]
        selected_q_idx = st.selectbox("প্রশ্ন সিলেক্ট করুন:", range(len(q_options)), format_func=lambda i: q_options[i])
        if st.button("👉 এই নির্বাচিত প্রশ্নটি চ্যাটে পাঠান", key="btn_run_selected_q", use_container_width=True):
            selected_q_text = test_questions[selected_q_idx]["question"]
            st.session_state.preset_prompt = selected_q_text
            st.rerun()

    st.markdown("---")

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                c_html = "".join([
                    f"<a href='{c['source_url']}' target='_blank' class='citation-badge'>📖 {c['chapter_name']}</a>"
                    for c in msg["citations"]
                ])
                st.markdown(f"<div style='margin-top:10px;'><strong>উদ্ধৃত উৎস ও পরিচ্ছেদ:</strong><br>{c_html}</div>", unsafe_allow_html=True)
                
            if msg.get("retrieved_chunks"):
                with st.expander("🔍 উদ্ধারকৃত ভেক্টর টেক্সট খণ্ডসমূহ (Retrieved Vector Chunks)"):
                    for idx, ch in enumerate(msg["retrieved_chunks"], 1):
                        st.markdown(f"**খণ্ড #{idx} | অধ্যায়: `{ch['metadata'].get('chapter_name', '')}` | ডিস্ট্যান্স স্কোর: `{ch['score']:.4f}`**")
                        st.markdown(f"> *{ch['content']}*")
                        st.divider()

    # Chat input
    user_query = st.chat_input("সক্রিয় গ্রন্থ 'চাঁদের পাহাড়' সম্পর্কে আপনার প্রশ্ন বাংলায় লিখুন...")
    
    # Handle preset prompt if triggered
    if "preset_prompt" in st.session_state and st.session_state.preset_prompt:
        user_query = st.session_state.preset_prompt
        del st.session_state.preset_prompt

    if user_query:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("উপন্যাসের পরিচ্ছেদগুলো ভেক্টর স্পেসে অনুসন্ধান ও বিশ্লেষণ করা হচ্ছে..."):
                try:
                    from src.vector_store import load_faiss_vector_store
                    from src.rag_pipeline import ChanderPaharRAG, get_llm
                    
                    if not os.path.exists(INDEX_PATH):
                        st.error("❌ ভেক্টর ইনডেক্স পাওয়া যায়নি! অনুগ্রহ করে প্রথমে ইনডেক্সার তৈরি করুন।")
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
                    
                    # Render citations
                    if result["citations"]:
                        c_html = "".join([
                            f"<a href='{c['source_url']}' target='_blank' class='citation-badge'>📖 {c['chapter_name']}</a>"
                            for c in result["citations"]
                        ])
                        st.markdown(f"<div style='margin-top:10px;'><strong>উদ্ধৃত উৎস ও পরিচ্ছেদ:</strong><br>{c_html}</div>", unsafe_allow_html=True)
                        
                    # Render retrieved chunks expander
                    with st.expander("🔍 উদ্ধারকৃত ভেক্টর টেক্সট খণ্ডসমূহ (Retrieved Vector Chunks)"):
                        for idx, ch in enumerate(result["retrieved_documents"], 1):
                            st.markdown(f"**খণ্ড #{idx} | অধ্যায়: `{ch['metadata'].get('chapter_name', '')}` | ডিস্ট্যান্স স্কোর: `{ch['score']:.4f}`**")
                            st.markdown(f"> *{ch['content']}*")
                            st.divider()

                    # Save to chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "citations": result["citations"],
                        "retrieved_chunks": result["retrieved_documents"]
                    })
                    
                except Exception as e:
                    st.error(f"উত্তর প্রক্রিয়াকরণে ত্রুটি হয়েছে: {str(e)}")

# ----------------- TAB 2: BENCHMARK & EVALUATION -----------------
with tab_benchmark:
    st.markdown("### 🎯 অ্যাসাইনমেন্টের ১০টি টেস্ট প্রশ্ন ও গ্রাউন্ড ট্রুথ (Benchmark Ground Truth)")
    st.markdown(
        "অ্যাসাইনমেন্টের সম্পূর্ণ মূল্যায়ন নিশ্চিত করতে উপন্যাসের সূচনা, মধ্যভাগ, ক্লাইম্যাক্স ও উপসংহার থেকে ৯টি তথ্যভিত্তিক প্রশ্ন "
        "এবং ১টি উপন্যাসের বহির্ভূত (Out-of-book negative control) প্রশ্ন অন্তর্ভুক্ত করা হয়েছে।"
    )
    
    questions = load_test_questions()
    for q in questions:
        is_oob = q.get("type") == "out_of_book_negative_control"
        badge_style = "background:rgba(234, 179, 8, 0.15); color:#eab308; border:1px solid rgba(234, 179, 8, 0.3);" if is_oob else "background:rgba(16, 185, 129, 0.15); color:#10b981; border:1px solid rgba(16, 185, 129, 0.3);"
        type_label = "⚠️ বহির্ভূত প্রশ্ন (Anti-Hallucination Control)" if is_oob else "✅ উপন্যাসের তথ্যভিত্তিক (In-Book Factual)"
        
        with st.container(border=True):
            cols = st.columns([0.18, 0.82])
            with cols[0]:
                st.markdown(f"#### Q{q['id']}")
                st.markdown(f"<span style='{badge_style} padding:3px 10px; border-radius:12px; font-size:11.5px; font-weight:600;'>{type_label}</span>", unsafe_allow_html=True)
            with cols[1]:
                st.markdown(f"**প্রশ্ন:** {q['question']}")
                st.markdown(f"**প্রত্যাশিত পরিচ্ছেদ:** `{q['expected_chapter']}`")
                st.markdown(f"**প্রত্যাশিত উত্তর:** *{q['expected_answer']}*")
                
    st.divider()
    st.markdown("### 🏆 বোনাস মূল্যায়ন (+১০ মার্কস): দুটি চাঙ্কিং কৌশলের হিট-রেট তুলনা (Chunking Strategy Benchmark)")
    st.markdown("উইকিসংকলনের বাংলা গদ্যের জন্য оптималь চাঙ্ক সাইজ ও ওভারল্যাপ নির্ণয়ে দুটি ভিন্ন কৌশলের রিট্রিভাল নির্ভুলতা পরিমাপ করা হয়েছে:")
    
    if os.path.exists(EVAL_JSON_PATH):
        with open(EVAL_JSON_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            
        col1, col2 = st.columns(2)
        for i, res in enumerate(eval_data):
            target_col = col1 if i == 0 else col2
            with target_col:
                with st.container(border=True):
                    st.subheader(res["name"])
                    st.markdown(f"**চাঙ্ক সাইজ**: `{res['chunk_size']} chars` | **ওভারল্যাপ**: `{res['chunk_overlap']} chars`")
                    st.markdown(f"**মোট টেক্সট খণ্ড**: `{res['total_chunks']}` টি")
                    m = res["metrics"]
                    
                    mc1, mc2 = st.columns(2)
                    mc1.metric("Hit-Rate @ 1", f"{m.get('Hit_Rate@1', 0)*100:.1f}%")
                    mc2.metric("Hit-Rate @ 3", f"{m.get('Hit_Rate@3', 0)*100:.1f}%")
                    
                    mc3, mc4 = st.columns(2)
                    mc3.metric("Hit-Rate @ 5", f"{m.get('Hit_Rate@5', 0)*100:.1f}%")
                    mc4.metric("MRR (Mean Reciprocal Rank)", f"{m.get('MRR', 0):.3f}")
    else:
        st.info("হিট-রেট মূল্যায়ন মেমোরিতে সরাসরি দেখার জন্য টার্মিনালে `python src/evaluator.py` রান করুন।")

# ----------------- TAB 3: BOOK OVERVIEW -----------------
with tab_book_info:
    st.markdown("### 📖 সক্রিয় গ্রন্থ অ্যানালিটিক্স ও মেটাডাটা ('চাঁদের পাহাড়')")
    chapters_meta = load_book_metadata()
    if chapters_meta:
        total_chaps = len(chapters_meta)
        total_w = sum(c.get("word_count", 0) for c in chapters_meta)
        total_c = sum(c.get("char_count", 0) for c in chapters_meta)
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("মোট অধ্যায়/পরিচ্ছেদ", f"{total_chaps} টি")
        m2.metric("মোট শব্দ সংখ্যা", f"{total_w:,}")
        m3.metric("মোট অক্ষর সংখ্যা", f"{total_c:,}")
        m4.metric("উৎস আর্কাইভ", "bn.wikisource.org")
        
        st.divider()
        st.markdown("#### সম্পূর্ণ ১৫টি পরিচ্ছেদের ইনডেক্স ও উইকিসংকলন লিংক")
        chap_table = [
            {
                "অধ্যায় ক্রম": c.get("chapter_num", "-"),
                "পরিচ্ছেদের নাম": c.get("chapter_name", ""),
                "শব্দ সংখ্যা": c.get("word_count", 0),
                "বর্ণ সংখ্যা": c.get("char_count", 0),
                "উইকিসংকলন পেজ লিংক": c.get("source_url", "")
            }
            for c in chapters_meta
        ]
        st.dataframe(chap_table, use_container_width=True)
