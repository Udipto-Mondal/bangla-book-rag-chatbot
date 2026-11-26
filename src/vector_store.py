"""
Vector store management using FAISS and HuggingFace SentenceTransformers embeddings.
"""

import os
from typing import List, Optional, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

LOCAL_MODEL_DIR = os.path.join(os.environ.get("USERPROFILE", ""), ".cache", "models", "paraphrase-multilingual-MiniLM-L12-v2")
DEFAULT_EMBEDDING_MODEL = LOCAL_MODEL_DIR if os.path.exists(LOCAL_MODEL_DIR) else "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ALT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

def get_embedding_function(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = "cpu"
) -> HuggingFaceEmbeddings:
    """Initialize HuggingFace multilingual embeddings wrapper."""
    # Resolve local cached model if available
    target_model = model_name
    if model_name == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" and os.path.exists(LOCAL_MODEL_DIR):
        target_model = LOCAL_MODEL_DIR
        
    encode_kwargs = {"normalize_embeddings": True}
    model_kwargs = {"device": device}
    
    return HuggingFaceEmbeddings(
        model_name=target_model,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

def build_faiss_vector_store(
    documents: List[Document],
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    index_path: Optional[str] = None
) -> FAISS:
    """Build and optionally save a FAISS vector index from documents."""
    embeddings = get_embedding_function(model_name=embedding_model_name)
    vector_store = FAISS.from_documents(documents, embeddings)
    
    if index_path:
        os.makedirs(index_path, exist_ok=True)
        vector_store.save_local(index_path)
        print(f"FAISS index successfully saved to: {index_path}")
        
    return vector_store

def load_faiss_vector_store(
    index_path: str,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
) -> FAISS:
    """Load a persisted FAISS vector index."""
    embeddings = get_embedding_function(model_name=embedding_model_name)
    vector_store = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vector_store

def search_documents_with_scores(
    vector_store: FAISS,
    query: str,
    top_k: int = 4
) -> List[Tuple[Document, float]]:
    """Retrieve top-k documents along with similarity / distance scores."""
    return vector_store.similarity_search_with_score(query, k=top_k)
