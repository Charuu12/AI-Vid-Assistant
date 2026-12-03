from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

from groq import RateLimitError

import os
import time
import json
import hashlib

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "openai/gpt-oss-120b"

CHUNK_SIZE = 2500
CHUNK_OVERLAP = 150

CACHE_VERSION = "v1"

CACHE_DIR = (
    Path(__file__).resolve().parent.parent
    / "cache"
    / "summaries"
)

CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LLM CONFIGURATION
# ==========================================

def get_llm(max_tokens=1024):

    return ChatGroq(
        model=MODEL_NAME,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3,
        max_tokens=max_tokens
    )


# ==========================================
# RATE LIMIT HANDLING
# ==========================================

def invoke_with_retry(chain, inputs, max_retries=5):

    for attempt in range(max_retries + 1):

        try:

            return chain.invoke(inputs)

        except RateLimitError:

            if attempt == max_retries:
                raise

            wait_time = min(2 ** (attempt + 1), 30)

            print(
                f"\n[Groq] Rate limit reached. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)


# ==========================================
# CACHE MANAGEMENT
# ==========================================

def get_cache_path(transcript):

    transcript_hash = hashlib.sha256(
        transcript.encode("utf-8")
    ).hexdigest()

    cache_key = hashlib.sha256(
        f"{CACHE_VERSION}_{MODEL_NAME}_{CHUNK_SIZE}_"
        f"{CHUNK_OVERLAP}_{transcript_hash}".encode("utf-8")
    ).hexdigest()

    return CACHE_DIR / f"{cache_key}.json"


def load_cache(cache_path, total_chunks):

    if not cache_path.exists():

        return {
            "chunk_summaries": [None] * total_chunks,
            "final_summary": None
        }

    try:

        with open(cache_path, "r", encoding="utf-8") as f:

            cache = json.load(f)

        if len(cache.get("chunk_summaries", [])) != total_chunks:
            raise ValueError("Cache chunk count mismatch")

        print("\n[Cache] Existing summary cache found.")

        return cache

    except (json.JSONDecodeError, OSError, ValueError):

        print("\n[Cache] Invalid cache. Starting fresh.")

        return {
            "chunk_summaries": [None] * total_chunks,
            "final_summary": None
        }


def save_cache(cache_path, cache):

    temp_path = cache_path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:

        json.dump(
            cache,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Atomic replacement prevents partially written cache files.
    temp_path.replace(cache_path)


# ==========================================
# TRANSCRIPT SPLITTING
# ==========================================

def split_transcript(transcript: str) -> list:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_text(transcript)


# ==========================================
# SUMMARIZATION
# ==========================================

def summarize(transcript: str) -> str:

    if not transcript or not transcript.strip():

        return "No transcript available for summarization."

    start_time = time.perf_counter()

    # --------------------------------------
    # SPLIT TRANSCRIPT
    # --------------------------------------

    chunks = split_transcript(transcript)

    total_chunks = len(chunks)

    print(f"\nTotal chunks: {total_chunks}")

    # --------------------------------------
    # LOAD CACHE
    # --------------------------------------

    cache_path = get_cache_path(transcript)

    cache = load_cache(cache_path, total_chunks)

    # Check if final summary already exists.

    if cache.get("final_summary"):

        print("\n[Cache] Final summary found.")

        return cache["final_summary"]

    # --------------------------------------
    # MAP STAGE
    # --------------------------------------

    llm = get_llm(max_tokens=512)

    map_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are summarizing a portion of a video transcript. "
                "Create a concise summary while preserving the main ideas, "
                "important explanations, facts, numbers, and examples. "
                "Keep the summary between 100 and 150 words. "
                "Prioritize important information over minor details. "
                "Do not add information that is not present in the transcript. "
                "If the text contains Hindi-English mixed speech, understand "
                "the meaning and summarize it in clear English."
            ),

            ("human", "{text}")
        ]
    )

    map_chain = map_prompt | llm | StrOutputParser()

    chunk_summaries = cache["chunk_summaries"]

    map_start = time.perf_counter()

    for index, chunk in enumerate(chunks):

        # ----------------------------------
        # CHECK CACHE
        # ----------------------------------

        if chunk_summaries[index]:

            print(
                f"\n[Cache] Chunk {index + 1}/{total_chunks} "
                f"loaded. Skipping API call."
            )

            continue

        # ----------------------------------
        # GENERATE SUMMARY
        # ----------------------------------

        print(
            f"\nSummarizing chunk {index + 1}/{total_chunks}..."
        )

        chunk_summary = invoke_with_retry(
            map_chain,
            {"text": chunk}
        )

        chunk_summaries[index] = chunk_summary

        # Save immediately after successful generation.

        save_cache(cache_path, cache)

        print(
            f"[Cache] Chunk {index + 1} saved."
        )

    map_elapsed = time.perf_counter() - map_start

    print("\nAll chunks summarized.")

    print(
        f"Chunk summarization time: {map_elapsed:.2f}s"
    )

    # --------------------------------------
    # REDUCE STAGE
    # --------------------------------------

    combined = "\n\n".join(chunk_summaries)

    print(
        f"Combined summary characters: {len(combined)}"
    )

    reduce_llm = get_llm(max_tokens=2048)

    combined_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert video summarizer. "
                "Combine the partial summaries into one coherent and "
                "well-organized summary. "
                "Remove repeated information, preserve important concepts, "
                "facts, explanations and examples, and maintain the logical "
                "flow of the video. "
                "Use clear headings and bullet points. "
                "Do not add information that is not present in the summaries."
            ),

            ("human", "{text}")
        ]
    )

    combined_chain = combined_prompt | reduce_llm | StrOutputParser()

    print("\nGenerating final summary...")

    final_summary = invoke_with_retry(
        combined_chain,
        {"text": combined}
    )

    # --------------------------------------
    # SAVE FINAL SUMMARY
    # --------------------------------------

    cache["final_summary"] = final_summary

    save_cache(cache_path, cache)

    print("\n[Cache] Final summary saved.")

    total_elapsed = time.perf_counter() - start_time

    print("\nSummary completed.")

    print(
        f"Total summarization time: {total_elapsed:.2f}s"
    )

    return final_summary


# ==========================================
# VIDEO TITLE GENERATION
# ==========================================

def generate_title(summary: str) -> str:

    if not summary or not summary.strip():

        return "Untitled Video"

    llm = get_llm(max_tokens=256)

    title_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Based on the video summary, generate a short "
                "professional video title. "
                "Maximum 8 words. "
                "Only return the title, nothing else."
                "Respond in plain text with simple dashes for bullets. Do not use markdown formatting like ** or #."
            ),

            ("human", "{text}")
        ]
    )

    title_chain = title_prompt | llm | StrOutputParser()

    return invoke_with_retry(
        title_chain,
        {"text": summary}
    )