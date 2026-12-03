import os
import uuid
import gc
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# Configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHROMA_DIR = os.path.join(BASE_DIR, "vector_db")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(CHROMA_DIR, exist_ok=True)


# Cached embedding model
@lru_cache(maxsize=1)
def get_embeddings():
    return FastEmbedEmbeddings(
        model_name=EMBEDDING_MODEL,
        max_length=256,
        threads=1,
        batch_size=1
    )


def build_vector_store(transcript: str) -> Chroma:

    print("Building vector store...")

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    # Generate a unique collection for every analysis
    collection_name = f"video_{uuid.uuid4().hex}"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_text(transcript)

    docs = [
        Document(
            page_content=chunk,
            metadata={"chunk_index": i}
        )
        for i, chunk in enumerate(chunks)
    ]

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    # Process one chunk at a time
    for i, doc in enumerate(docs):
        vector_store.add_documents([doc])

        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(docs)} chunks.")

    print(f"Stored {len(docs)} documents.")
    print(f"Collection created: {collection_name}")

    # Release embedding model after indexing
    vector_store._embedding_function = None
    get_embeddings.cache_clear()

    del embeddings
    gc.collect()

    print("Embedding model released after indexing.")

    return vector_store


def load_vector_store(collection_name: str) -> Chroma:

    """Load a previously created video collection."""

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store


def get_retriever(vector_store: Chroma, k: int = 4):

    # Reload embeddings for query retrieval
    if vector_store._embedding_function is None:
        vector_store._embedding_function = get_embeddings()

    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": 15,
            "lambda_mult": 0.6
        }
    )