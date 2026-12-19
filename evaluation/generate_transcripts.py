import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python's import path
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from utils.audio_processor import process_input
from core.transcriber import transcribe_all

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data" / "transcripts"

VIDEOS = {
    "scalable_rag_architecture": "https://youtu.be/4KiiKQ9RVvA?si=obi7iWY0O5btsYbp",
    "jay_shetty_confidence": "https://youtu.be/exo0OkamCnc?si=8kOGfjNCuOK0BS_t"
}


def generate_transcript(video_id, url):

    output_path = OUTPUT_DIR / f"{video_id}.txt"

    # Avoid overwriting existing transcripts
    if output_path.exists():
        print(f"Transcript already exists: {output_path}")
        return

    print(f"\nProcessing: {video_id}")

    # Extract and process audio
    chunks = process_input(url)

    # Transcribe audio chunks using Groq Whisper
    transcript = transcribe_all(
        chunks,
        language="english"
    )

    # Create output directory if it doesn't exist
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save transcript
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(f"\nTranscript saved: {output_path}")
    print(f"Characters: {len(transcript)}")


if __name__ == "__main__":

    for video_id, url in VIDEOS.items():
        generate_transcript(video_id, url)