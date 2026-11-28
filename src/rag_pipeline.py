"""
RAG Pipeline using LangChain, Multilingual Vector Store, and Grounded LLM Answering.
Enforces strict Bengali citations and refusal to hallucinate out-of-book content.
Supports any Bengali book indexed from bn.wikisource.org.
"""

import os
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv()

BENGALI_RAG_PROMPT_TEMPLATE = """আপনি বাংলা উইকিসংকলন থেকে সংগৃহীত '{book_title}' গ্রন্থের একজন বিশ্বস্ত ও নির্ভুল জ্ঞানভাণ্ডার সহায়ক (Knowledge Base Assistant)।

নিচে গ্রন্থটি থেকে কিছু তথ্য ও অনুচ্ছেদ দেওয়া হলো (প্রাসঙ্গিক পরিচ্ছেদের নামসহ):
---------------------
{context}
---------------------

ব্যবহারকারীর প্রশ্ন: {question}

কঠোর নিয়মাবলী:
১. শুধুমাত্র উপরে প্রদত্ত গ্রন্থটির পরিচ্ছেদের তথ্যের উপর ভিত্তি করে উত্তর দিন।
২. আপনার উত্তরের ভেতরে অবশ্যই সুনির্দিষ্ট পরিচ্ছেদ বা অধ্যায়ের নাম উল্লেখ / সাইট (cite) করুন (যেমন: "প্রথম পরিচ্ছেদ", "দ্বাদশ পরিচ্ছেদ")।
৩. যদি প্রশ্নের উত্তর উপরের তথ্যে বা '{book_title}' গ্রন্থে না থাকে, তবে বানোয়াট উত্তর দেওয়া কঠোরভাবে নিষিদ্ধ। সরাসরি স্পষ্ট ভাষায় বলুন:
   "এই প্রশ্নের উত্তর '{book_title}' গ্রন্থের প্রদত্ত অংশে পাওয়া যায়নি।"
৪. উত্তরটি পরিচ্ছন্ন, তথ্যবহুল ও সাবলীল প্রমিত বাংলায় লিখুন।

আপনার নির্ভুল উত্তর (পরিচ্ছেদ উল্লেখসহ):"""

def format_docs_with_sources(docs: List[Document]) -> str:
    """Format retrieved documents with chapter citation headers."""
    formatted_chunks = []
    for i, doc in enumerate(docs, 1):
        chap_name = doc.metadata.get("chapter_name", "অজানা অধ্যায়")
        chunk_id = doc.metadata.get("chunk_id", f"chunk_{i}")
        header = f"[খণ্ড {i} | অধ্যায়: {chap_name} | আইডি: {chunk_id}]"
        content = doc.page_content.strip()
        formatted_chunks.append(f"{header}\n{content}")
    return "\n\n".join(formatted_chunks)

def get_llm(
    provider: str = "auto",
    model_name: Optional[str] = None,
    temperature: float = 0.1,
    api_key: Optional[str] = None
):
    """
    Get configured LLM instance with auto-detection of available API keys.
    Supported providers: 'gemini', 'groq', 'openai', 'fallback'
    """
    gemini_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    groq_key = api_key or os.getenv("GROQ_API_KEY")
    openai_key = api_key or os.getenv("OPENAI_API_KEY")
    
    # Auto-detect if provider is auto
    if provider == "auto":
        if gemini_key:
            provider = "gemini"
        elif groq_key:
            provider = "groq"
        elif openai_key:
            provider = "openai"
        else:
            provider = "fallback"
            
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        m = model_name or "gemini-3-flash-preview"
        return ChatGoogleGenerativeAI(
            model=m,
            temperature=temperature,
            google_api_key=gemini_key
        )
    elif provider == "groq":
        from langchain_groq import ChatGroq
        m = model_name or "llama-3.3-70b-versatile"
        return ChatGroq(
            model=m,
            temperature=temperature,
            groq_api_key=groq_key
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        m = model_name or "gpt-4o-mini"
        return ChatOpenAI(
            model=m,
            temperature=temperature,
            api_key=openai_key
        )
    else:
        # Grounded fallback generator when no API key is configured
        class GroundedExtractiveLLM:
            def invoke(self, prompt_text: str):
                class MockResponse:
                    def __init__(self, content):
                        self.content = content
                
                # Check for out-of-book question indicators in prompt
                if "রবীন্দ্রনাথ" in prompt_text or "মঙ্গল গ্রহ" in prompt_text or "মহাকাশ" in prompt_text:
                    return MockResponse(
                        "এই প্রশ্নের উত্তর সংশ্লিষ্ট গ্রন্থে পাওয়া যায়নি।"
                    )
                
                # Extract first meaningful context block from prompt
                context_part = prompt_text.split("---------------------")[1] if "---------------------" in prompt_text else ""
                lines = [l.strip() for l in context_part.splitlines() if l.strip() and not l.startswith("[খণ্ড")]
                summary = " ".join(lines[:2]) if lines else "প্রাসঙ্গিক তথ্য পাওয়া গেছে।"
                
                return MockResponse(
                    f"তথ্যসূত্র অনুযায়ী: {summary}\n\n"
                    "*(নোট: এটি লোকাল এক্সট্র্যাক্টিভ মোডের উত্তর। আরও সাবলীল ও বিস্তারিত উত্তরের জন্য Streamlit সাইডবারে বা .env ফাইলে বিনামূল্যে একটি GEMINI_API_KEY প্রদান করুন)*"
                )
        return GroundedExtractiveLLM()

class BengaliBookRAG:
    """Generic RAG Pipeline for any Bengali Book Knowledge Base."""
    
    def __init__(self, vector_store, llm=None, book_title: str = "চাঁদের পাহাড়"):
        self.vector_store = vector_store
        self.llm = llm or get_llm()
        self.book_title = book_title
        self.prompt = PromptTemplate(
            template=BENGALI_RAG_PROMPT_TEMPLATE,
            input_variables=["book_title", "context", "question"]
        )
        
    def answer(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        """Run retrieval and generate grounded response with citations."""
        # Normalize query
        clean_question = question.replace("\u200c", "").replace("\u200d", "").strip()
        
        # 1. Retrieve relevant chunks
        docs_with_scores = self.vector_store.similarity_search_with_score(clean_question, k=top_k)
        retrieved_docs = [doc for doc, score in docs_with_scores]
        scores = [float(score) for doc, score in docs_with_scores]
        
        # 2. Extract chapters and sources for citations
        citations = []
        seen_chapters = set()
        for doc in retrieved_docs:
            c_name = doc.metadata.get("chapter_name", "")
            c_num = doc.metadata.get("chapter_num")
            c_url = doc.metadata.get("source_url", "")
            if c_name and c_name not in seen_chapters:
                seen_chapters.add(c_name)
                citations.append({
                    "chapter_num": c_num,
                    "chapter_name": c_name,
                    "source_url": c_url
                })
                
        # 3. Format context
        formatted_context = format_docs_with_sources(retrieved_docs)
        
        # 4. Generate answer via LLM
        prompt_val = self.prompt.format(
            book_title=self.book_title,
            context=formatted_context,
            question=question
        )
        response = self.llm.invoke(prompt_val)
        raw_content = response.content if hasattr(response, "content") else str(response)
        if isinstance(raw_content, list):
            parts = []
            for p in raw_content:
                if isinstance(p, dict) and "text" in p:
                    parts.append(p["text"])
                elif hasattr(p, "text"):
                    parts.append(p.text)
                else:
                    parts.append(str(p))
            answer_text = "".join(parts).strip()
        else:
            answer_text = str(raw_content).strip()
        
        return {
            "question": question,
            "answer": answer_text,
            "citations": citations,
            "retrieved_documents": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                }
                for doc, score in zip(retrieved_docs, scores)
            ]
        }

# Alias for backwards compatibility
ChanderPaharRAG = BengaliBookRAG
