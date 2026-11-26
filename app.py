"""
Streamlit Web Application: Bengali Knowledge Base Chatbot for Chander Pahar (চাঁদের পাহাড়).
Features:
 - LangChain RAG Pipeline with FAISS Vector Store
 - Multilingual SentenceTransformers Embeddings
 - Strict Chapter / Section Citations
 - Anti-Hallucination Guardrails
 - Multi-LLM Support (Gemini, Groq, OpenAI, Extractive Local)
 - 10 Test Questions Quick-Launcher
 - Bonus Evaluation & Hit-Rate Benchmark Viewer
"""

import os
import json
import streamlit as st
from dotenv import load_dotenv

# Set page configuration
st.set_page_config(
    page_title="চাঁদের পাহাড় — Knowledge Base Chatbot",
    page_icon="📖",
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
MODEL_LOCAL_DIR = os.path.join(os.environ.get("USERPROFILE", ""), ".cache", "models", "paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_resource(show_spinner="ভেক্টর ডাটাবেস ও এম্বেডিং মডেল লোড হচ্ছে...")
def load_rag_pipeline(embedding_model_path_or_name: str, index_dir: str):
    """Cached loader for vector store and RAG pipeline."""
    from src.vector_store import load_faiss_vector_store
    from src.rag_pipeline import ChanderPaharRAG, get_llm
    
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
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Wikisource-logo.svg/120px-Wikisource-logo.svg.png", width=60)
    st.title("নিয়ন্ত্রণ প্যানেল (Settings)")
    st.caption("বাংলা উইকিসংকলন RAG অ্যাসাইনমেন্ট")
    
    st.markdown("---")
    st.subheader("🤖 LLM মডেল নির্বাচন")
    llm_choice = st.selectbox(
        "LLM Provider",
        options=["auto", "gemini", "groq", "openai", "fallback"],
        format_func=lambda x: {
            "auto": "⚡ Auto-Detect Available API Key",
            "gemini": "✨ Google Gemini (1.5 Flash)",
            "groq": "🚀 Groq (Llama 3.3 70B)",
            "openai": "🧠 OpenAI (GPT-4o-mini)",
            "fallback": "🛡️ Local Extractive Mode (No Key)"
        }[x],
        index=0
    )
    
    api_key_input = st.text_input(
        "API Key (ঐচ্ছিক / .env থেকে স্বয়ংক্রিয় লোড)",
        type="password",
        help="Gemini / Groq / OpenAI API key প্রদান করুন। খালি রাখলে .env ফাইল থেকে নেওয়া হবে।"
    )
    
    st.markdown("---")
    st.subheader("⚙️ রিট্রিভাল প্যারামিটার")
    top_k = st.slider("উদ্ধারকৃত খণ্ডের সংখ্যা (Top-K Chunks)", min_value=1, max_value=10, value=5, step=1)
    
    st.markdown("---")
    st.subheader("📚 উপন্যাসের তথ্য")
    st.markdown("""
    - **বই**: চাঁদের পাহাড়
    - **লেখক**: বিভূতিভূষণ বন্দ্যোপাধ্যায়
    - **উৎস**: [bn.wikisource.org](https://bn.wikisource.org/wiki/চাঁদের_পাহাড়)
    - **এম্বেডিং**: `paraphrase-multilingual-MiniLM-L12-v2`
    - **ভেক্টর স্টোর**: FAISS
    - **চাঙ্কিং**: বাংলা দাঁড়ি-সচেতন (৬০০ অক্ষর, ১০০ ওভারল্যাপ)
    """)
    
    st.markdown("---")
    if st.button("🔄 চ্যাট হিস্ট্রি মুছুন (Clear Chat)"):
        st.session_state.messages = []
        st.rerun()

# ----------------- MAIN UI -----------------
st.title("📖 চাঁদের পাহাড় — Knowledge Base Chatbot")
st.markdown(
    "**বিভূতিভূষণ বন্দ্যোপাধ্যায়ের কালজয়ী রোমাঞ্চকর উপন্যাস 'চাঁদের পাহাড়'-এর জন্য একটি নির্ভরযোগ্য RAG চ্যাটবট।**  \n"
    "*প্রতিটি উত্তরের সাথে সংশ্লিষ্ট পরিচ্ছেদের নাম উল্লেখ করা হয় এবং উপন্যাসে না থাকলে বানোয়াট উত্তর দেওয়া হয় না।*"
)

# Tabs
tab_chat, tab_benchmark, tab_book_info = st.tabs([
    "💬 চ্যাট ইন্টারফেস (Chat)",
    "📊 ১০টি টেস্ট প্রশ্ন ও মূল্যায়ন (Benchmark & Bonus)",
    "📑 সূচিপত্র ও পরিসংখ্যান (Book Overview)"
])

# Initialize session state for messages
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "নমস্কার! আমি 'চাঁদের পাহাড়' উপন্যাসের নলেজ বেস অ্যাসিস্ট্যান্ট। শঙ্কর, ডিয়েগো আলভারেজ, রিখটার্সভেল্ডের হলুদ হীরা বা আফ্রিকার রোমাঞ্চকর অভিযান নিয়ে আপনার যেকোনো প্রশ্ন জিজ্ঞাসা করতে পারেন!",
            "citations": []
        }
    ]

# ----------------- TAB 1: CHAT -----------------
with tab_chat:
    # Quick Test Questions Launcher
    test_questions = load_test_questions()
    if test_questions:
        with st.expander("⚡ দ্রুত পরীক্ষা করুন — নির্ধারিত ১০টি টেস্ট প্রশ্ন থেকে বেছে নিন"):
            q_options = [f"Q{q['id']}: {q['question']}" for q in test_questions]
            selected_q_idx = st.selectbox("একটি প্রশ্ন নির্বাচন করুন:", range(len(q_options)), format_func=lambda i: q_options[i])
            if st.button("👉 এই প্রশ্নটি চ্যাটে পাঠান"):
                selected_q_text = test_questions[selected_q_idx]["question"]
                st.session_state.preset_prompt = selected_q_text
                st.rerun()

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                c_html = " ".join([
                    f"<a href='{c['source_url']}' target='_blank' style='background:#e0f2fe; color:#0369a1; padding:3px 8px; border-radius:12px; text-decoration:none; font-size:12px; margin-right:5px;'>📖 {c['chapter_name']}</a>"
                    for c in msg["citations"]
                ])
                st.markdown(f"**উৎস ও পরিচ্ছেদ:** {c_html}", unsafe_allow_html=True)
                
            if msg.get("retrieved_chunks"):
                with st.expander("🔍 উদ্ধারকৃত প্রাসঙ্গিক অনুচ্ছেদ (Retrieved Chunks)"):
                    for idx, ch in enumerate(msg["retrieved_chunks"], 1):
                        st.markdown(f"**খণ্ড #{idx} | অধ্যায়: `{ch['metadata'].get('chapter_name', '')}` | দূরত্ব স্কোর: `{ch['score']:.4f}`**")
                        st.markdown(f"> *{ch['content']}*")
                        st.divider()

    # Chat input
    user_query = st.chat_input("চাঁদের পাহাড় সম্পর্কে আপনার প্রশ্ন বাংলায় লিখুন...")
    
    # Handle preset prompt if clicked from dropdown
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
            with st.spinner("উপন্যাসের পরিচ্ছেদগুলো থেকে অনুসন্ধান করা হচ্ছে..."):
                try:
                    from src.vector_store import load_faiss_vector_store
                    from src.rag_pipeline import ChanderPaharRAG, get_llm
                    
                    # Ensure index exists
                    if not os.path.exists(INDEX_PATH):
                        st.error("ভেক্টর ইনডেক্স পাওয়া যায়নি! অনুগ্রহ করে প্রথমে `python src/indexer.py` চালান।")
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
                        c_html = " ".join([
                            f"<a href='{c['source_url']}' target='_blank' style='background:#e0f2fe; color:#0369a1; padding:3px 8px; border-radius:12px; text-decoration:none; font-size:12px; margin-right:5px;'>📖 {c['chapter_name']}</a>"
                            for c in result["citations"]
                        ])
                        st.markdown(f"**উৎস ও পরিচ্ছেদ:** {c_html}", unsafe_allow_html=True)
                        
                    # Render retrieved chunks expander
                    with st.expander("🔍 উদ্ধারকৃত প্রাসঙ্গিক অনুচ্ছেদ (Retrieved Chunks)"):
                        for idx, ch in enumerate(result["retrieved_documents"], 1):
                            st.markdown(f"**খণ্ড #{idx} | অধ্যায়: `{ch['metadata'].get('chapter_name', '')}` | দূরত্ব স্কোর: `{ch['score']:.4f}`**")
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
    st.header("🎯 ১০টি টেস্ট প্রশ্ন ও মূল্যায়নের ফলাফল")
    st.markdown(
        "অ্যাসাইনমেন্টের নির্দেশনা অনুযায়ী উপন্যাসের বিভিন্ন পর্যায় থেকে ১০টি প্রশ্ন তৈরি করা হয়েছে। "
        "এর মধ্যে ৯টি উপন্যাসের সুনির্দিষ্ট ঘটনা ও তথ্যের উপর এবং ১টি উপন্যাসের বহির্ভূত (Out-of-book) প্রশ্ন যা হ্যালুসিনেশন রোধ যাচাই করে।"
    )
    
    questions = load_test_questions()
    for q in questions:
        badge_color = "#fef08a" if q.get("type") == "out_of_book_negative_control" else "#dcfce7"
        type_label = "⚠️ বহির্ভূত প্রশ্ন (Out-of-Book Control)" if q.get("type") == "out_of_book_negative_control" else "✅ উপন্যাসের তথ্য (In-Book Factual)"
        with st.container(border=True):
            cols = st.columns([0.15, 0.85])
            with cols[0]:
                st.markdown(f"### Q{q['id']}")
                st.markdown(f"<span style='background:{badge_color}; padding:2px 8px; border-radius:8px; font-size:11px;'>{type_label}</span>", unsafe_allow_html=True)
            with cols[1]:
                st.markdown(f"**প্রশ্ন:** {q['question']}")
                st.markdown(f"**প্রত্যাশিত অধ্যায়:** `{q['expected_chapter']}`")
                st.markdown(f"**প্রত্যাশিত উত্তর:** *{q['expected_answer']}*")
                
    st.divider()
    st.subheader("🏆 বোনাস (+১০ মার্কস): দুটি চাঙ্কিং কৌশলের হিট-রেট তুলনা (Hit-Rate Comparison)")
    
    # Load evaluation report if available
    eval_json_path = "evaluation_report.json"
    if os.path.exists(eval_json_path):
        with open(eval_json_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            
        col1, col2 = st.columns(2)
        for i, res in enumerate(eval_data):
            target_col = col1 if i == 0 else col2
            with target_col:
                with st.container(border=True):
                    st.subheader(res["name"])
                    st.markdown(f"**চাঙ্ক সাইজ**: `{res['chunk_size']} chars` | **ওভারল্যাপ**: `{res['chunk_overlap']} chars`")
                    st.markdown(f"**মোট খণ্ড**: `{res['total_chunks']}` টি")
                    m = res["metrics"]
                    st.metric("Hit-Rate @ 1", f"{m.get('Hit_Rate@1', 0)*100:.1f}%")
                    st.metric("Hit-Rate @ 3", f"{m.get('Hit_Rate@3', 0)*100:.1f}%")
                    st.metric("Hit-Rate @ 5", f"{m.get('Hit_Rate@5', 0)*100:.1f}%")
                    st.metric("MRR (Mean Reciprocal Rank)", f"{m.get('MRR', 0):.3f}")
    else:
        st.info("হিট-রেট মূল্যায়ন চালাতে টার্মিনালে `python src/evaluator.py` রান করুন।")

# ----------------- TAB 3: BOOK OVERVIEW -----------------
with tab_book_info:
    st.header("📖 'চাঁদের পাহাড়' উপন্যাসের পরিসংখ্যান")
    chapters_meta = load_book_metadata()
    if chapters_meta:
        total_chaps = len(chapters_meta)
        total_w = sum(c.get("word_count", 0) for c in chapters_meta)
        total_c = sum(c.get("char_count", 0) for c in chapters_meta)
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("মোট অধ্যায়/পরিচ্ছেদ", f"{total_chaps} টি")
        m2.metric("মোট শব্দ", f"{total_w:,}")
        m3.metric("মোট বর্ণ", f"{total_c:,}")
        m4.metric("উৎস প্ল্যাটফর্ম", "bn.wikisource.org")
        
        st.divider()
        st.subheader("অধ্যায়সমূহের তালিকা")
        chap_table = [
            {
                "অধ্যায় ক্রম": c.get("chapter_num", "-"),
                "পরিচ্ছেদের নাম": c.get("chapter_name", ""),
                "শব্দ সংখ্যা": c.get("word_count", 0),
                "বর্ণ সংখ্যা": c.get("char_count", 0),
                "উইকিসংকলন লিংক": c.get("source_url", "")
            }
            for c in chapters_meta
        ]
        st.dataframe(chap_table, use_container_width=True)
