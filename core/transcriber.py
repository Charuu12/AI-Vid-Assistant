import os
import time
import requests

from faster_whisper import WhisperModel
from pydub import AudioSegment


# ==========================================
# CONFIGURATION
# ==========================================

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")

SARVAM_STT_TRANSLATE_URL = (
    "https://api.sarvam.ai/speech-to-text-translate"
)

SARVAM_MODEL = os.getenv(
    "SARVAM_STT_MODEL",
    "saaras:v2.5"
)

SARVAM_PIECE_SECONDS = 25

CPU_THREADS = 3

SARVAM_MAX_RETRIES = 3

LANGUAGE_MAP = {
    "english": "en",
    "hindi": "hi"
}

SUPPORTED_LANGUAGES = [
    "english",
    "hindi",
    "hinglish"
]

_model = None

session = requests.Session()


# ==========================================
# LOAD WHISPER MODEL
# ==========================================

def load_model():

    global _model

    if _model is None:

        print("\nLoading Faster-Whisper model...")

        start = time.perf_counter()

        _model = WhisperModel(
            WHISPER_MODEL,
            device="cpu",
            compute_type="int8",
            cpu_threads=CPU_THREADS,
            num_workers=1
        )

        elapsed = time.perf_counter() - start

        print(
            f"Faster-Whisper loaded in {elapsed:.2f}s"
        )

    return _model


# ==========================================
# WHISPER TRANSCRIPTION
# ==========================================

def transcribe_chunk_whisper(
    chunk_path: str,
    language: str = "english"
) -> str:

    print("\n[Whisper] Starting transcription")

    start = time.perf_counter()

    model = load_model()

    language_code = LANGUAGE_MAP.get(
        language.lower()
    )

    print(f"[Whisper] Audio: {chunk_path}")
    print(f"[Whisper] Selected language: {language}")

    segments, info = model.transcribe(
        chunk_path,
        task="transcribe",
        language=language_code,
        beam_size=5,
        best_of=3,
        temperature=0,
        condition_on_previous_text=False,
        vad_filter=True,
        word_timestamps=False,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4
    )

    print(
        f"[Whisper] Detected language: {info.language}"
    )

    transcript_parts = []

    for segment in segments:

        text = segment.text.strip()

        if text:
            transcript_parts.append(text)

    transcript = " ".join(transcript_parts)

    elapsed = time.perf_counter() - start

    print(
        f"[Whisper] Completed in {elapsed:.2f}s | "
        f"Characters: {len(transcript)}"
    )

    return transcript


# ==========================================
# SARVAM API REQUEST
# ==========================================

def _send_to_sarvam(piece_path: str) -> str:

    if not SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is missing."
        )

    headers = {
        "api-subscription-key": SARVAM_API_KEY
    }

    for attempt in range(SARVAM_MAX_RETRIES):

        try:

            with open(piece_path, "rb") as f:

                files = {
                    "file": (
                        os.path.basename(piece_path),
                        f,
                        "audio/wav"
                    )
                }

                data = {
                    "model": SARVAM_MODEL,
                    "with_diarization": "false"
                }

                response = session.post(
                    SARVAM_STT_TRANSLATE_URL,
                    headers=headers,
                    files=files,
                    data=data,
                    timeout=120
                )

            # Retry temporary server errors and rate limits
            if response.status_code == 429 or response.status_code >= 500:

                if attempt < SARVAM_MAX_RETRIES - 1:

                    wait_time = 2 ** attempt

                    print(
                        f"[Sarvam] Temporary error. "
                        f"Retrying in {wait_time}s..."
                    )

                    time.sleep(wait_time)

                    continue

            response.raise_for_status()

            result = response.json()

            return result.get("transcript", "")

        except requests.exceptions.RequestException as e:

            if attempt == SARVAM_MAX_RETRIES - 1:
                raise RuntimeError(
                    f"Sarvam API request failed: {str(e)}"
                ) from e

            wait_time = 2 ** attempt

            print(
                f"[Sarvam] Request failed. "
                f"Retrying in {wait_time}s..."
            )

            time.sleep(wait_time)

    raise RuntimeError("Sarvam transcription failed.")


# ==========================================
# SARVAM TRANSCRIPTION
# ==========================================

def transcribe_chunk_sarvam(chunk_path: str) -> str:

    if not SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is missing."
        )

    start = time.perf_counter()

    audio = AudioSegment.from_wav(chunk_path)

    piece_ms = SARVAM_PIECE_SECONDS * 1000

    total_pieces = (
        len(audio) + piece_ms - 1
    ) // piece_ms

    transcript_parts = []

    for i, piece_start in enumerate(
        range(0, len(audio), piece_ms)
    ):

        piece = audio[
            piece_start:piece_start + piece_ms
        ]

        piece_path = f"{chunk_path}_sv_{i}.wav"

        try:

            piece.export(
                piece_path,
                format="wav"
            )

            print(
                f"[Sarvam] Piece {i + 1}/{total_pieces}"
            )

            text = _send_to_sarvam(piece_path)

            if text:
                transcript_parts.append(text)

        finally:

            if os.path.exists(piece_path):
                os.remove(piece_path)

    elapsed = time.perf_counter() - start

    print(
        f"[Sarvam] Chunk completed in {elapsed:.2f}s"
    )

    return " ".join(transcript_parts)


# ==========================================
# TRANSCRIPTION ROUTER
# ==========================================

def transcribe_chunk(
    chunk_path: str,
    language: str = "english"
) -> str:

    language = language.lower().strip()

    if language == "hinglish":

        return transcribe_chunk_sarvam(chunk_path)

    if language not in LANGUAGE_MAP:

        raise ValueError(
            f"Unsupported language: {language}. "
            "Choose English, Hindi or Hinglish."
        )

    return transcribe_chunk_whisper(
        chunk_path,
        language=language
    )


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

    if language == "hinglish":
        engine = "Sarvam AI"

    else:
        engine = "Faster-Whisper"

    print(f"\nUsing {engine} for transcription.")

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