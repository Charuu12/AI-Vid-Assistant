import os
import gc
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRANSCRIPT_DIR = os.path.join(BASE_DIR, "data", "transcripts")

CHROMA_DIR = os.path.join(BASE_DIR, "vector_db")

COLLECTION_NAME = "rag_evaluation"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(CHROMA_DIR, exist_ok=True)


# ==========================================
# CACHED EMBEDDING MODEL
# ==========================================

@lru_cache(maxsize=1)
def get_embeddings():

    return FastEmbedEmbeddings(
        model_name=EMBEDDING_MODEL,
        max_length=256,
        threads=1,
        batch_size=1
    )


# ==========================================
# BUILD VECTOR STORE
# ==========================================

def build_vector_store():

    print("Building evaluation vector store...")

    # Initialize text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    # Initialize embedding model
    embeddings = get_embeddings()

    # Create ChromaDB collection
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    # Rebuild only the evaluation collection
    vector_store.delete_collection()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    total_chunks = 0

    # ======================================
    # PROCESS TRANSCRIPTS
    # ======================================

    for filename in os.listdir(TRANSCRIPT_DIR):

        if not filename.endswith(".txt"):
            continue

        file_path = os.path.join(TRANSCRIPT_DIR, filename)

        video_id = os.path.splitext(filename)[0]

        print(f"\nProcessing: {video_id}")

        with open(file_path, "r", encoding="utf-8") as file:
            transcript = file.read()

        if not transcript.strip():
            print("Empty transcript. Skipping.")
            continue

        # Split transcript into chunks
        chunks = splitter.split_text(transcript)

        print(f"Generated {len(chunks)} chunks.")

        # Create documents with metadata
        docs = [
            Document(
                page_content=chunk,
                metadata={
                    "video_id": video_id,
                    "chunk_index": i
                }
            )
            for i, chunk in enumerate(chunks)
        ]

        # Store one chunk at a time
        for i, doc in enumerate(docs):

            doc_id = f"{video_id}_{i}"

            vector_store.add_documents(
                [doc],
                ids=[doc_id]
            )

            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(docs)} chunks.")

        total_chunks += len(docs)

        print(f"Stored {len(docs)} chunks for {video_id}.")

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n========== VECTOR DB SUMMARY ==========")

    print(f"Total chunks stored: {total_chunks}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Database location: {CHROMA_DIR}")

    print("\nVector database successfully created!")

    # Release embedding model
    vector_store._embedding_function = None
    get_embeddings.cache_clear()

    del embeddings
    gc.collect()

    print("Embedding model released after indexing.")

    return vector_store


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    build_vector_store()