import os
import time

from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

# ==========================================
# CONFIGURATION
# ==========================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

WHISPER_MODEL = "whisper-large-v3-turbo"

SUPPORTED_LANGUAGES = [
    "english",
    "hindi",
    "hinglish"
]

LANGUAGE_MAP = {
    "english": "en",
    "hindi": "hi"
}


# ==========================================
# GROQ CLIENT
# ==========================================

def get_groq_client():

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing.")

    return Groq(api_key=GROQ_API_KEY)


# ==========================================
# GROQ WHISPER TRANSCRIPTION
# ==========================================

def transcribe_chunk(
    chunk_path: str,
    language: str = "english"
) -> str:

    language = language.lower().strip()

    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language: {language}"
        )

    if not os.path.exists(chunk_path):
        raise FileNotFoundError(
            f"Audio file not found: {chunk_path}"
        )

    # Groq free-tier file limit
    file_size_mb = os.path.getsize(chunk_path) / (1024 * 1024)

    if file_size_mb > 25:
        raise ValueError(
            f"Audio chunk is {file_size_mb:.2f} MB. "
            "Keep chunks below 25 MB for the free tier."
        )

    print("\n[Groq Whisper] Starting transcription")

    start = time.perf_counter()

    client = get_groq_client()

    print(f"[Groq Whisper] Audio: {chunk_path}")
    print(f"[Groq Whisper] Language: {language}")

    transcription_options = {
        "model": WHISPER_MODEL,
        "response_format": "text"
    }

    # For Hinglish, allow automatic language detection
    if language in LANGUAGE_MAP:
        transcription_options["language"] = LANGUAGE_MAP[language]

    with open(chunk_path, "rb") as audio_file:

        transcript = client.audio.transcriptions.create(
            file=(
                os.path.basename(chunk_path),
                audio_file
            ),
            **transcription_options
        )

    elapsed = time.perf_counter() - start

    print(
        f"[Groq Whisper] Completed in {elapsed:.2f}s | "
        f"Characters: {len(transcript)}"
    )

    return transcript.strip()


# ==========================================
# TRANSCRIBE ALL CHUNKS
# ==========================================

def transcribe_all(
    chunks: list,
    language: str = "english"
) -> str:

    language = language.lower().strip()

    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language: {language}"
        )

    full_transcript = []

    print("\nUsing Groq Whisper for transcription.")

    overall_start = time.perf_counter()

    for i, chunk in enumerate(chunks):

        print(
            f"\n========== CHUNK {i + 1}/{len(chunks)} =========="
        )

        chunk_start = time.perf_counter()

        text = transcribe_chunk(
            chunk,
            language=language
        )

        if text:
            full_transcript.append(text)

        chunk_elapsed = time.perf_counter() - chunk_start

        print(
            f"Chunk {i + 1} completed in "
            f"{chunk_elapsed:.2f}s"
        )

    total_elapsed = time.perf_counter() - overall_start

    print("\n================================")
    print("TRANSCRIPTION COMPLETE")
    print(f"Total time: {total_elapsed:.2f}s")
    print(f"Total chunks: {len(chunks)}")
    print("================================")

    return " ".join(full_transcript)