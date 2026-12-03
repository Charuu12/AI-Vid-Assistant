import os
import shutil
import yt_dlp

from pydub import AudioSegment
from pydub.silence import detect_silence


# Download directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOWNLOAD_DIR = os.path.join(BASE_DIR, "downloads")

os.makedirs(DOWNLOAD_DIR, exist_ok=True)


# Cross-platform FFmpeg configuration
FFMPEG_PATH = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg")

if FFMPEG_PATH:
    AudioSegment.converter = FFMPEG_PATH
    AudioSegment.ffmpeg = FFMPEG_PATH
else:
    print("WARNING: FFmpeg not found. Audio conversion may fail.")


def download_youtube_audio(url: str) -> str:

    output_path = os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "quiet": True,
        "no_warnings": True,
    }

    if FFMPEG_PATH:
        ydl_opts["ffmpeg_location"] = FFMPEG_PATH

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:

        info = ydl.extract_info(url, download=True)

        filename = (
            os.path.splitext(ydl.prepare_filename(info))[0]
            + ".wav"
        )

    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"Downloaded audio file not found: {filename}"
        )

    return filename


def convert_to_wav(input_path: str) -> str:
    """Convert audio/video files to mono 16kHz WAV."""

    output_path = os.path.splitext(input_path)[0] + "_converted.wav"

    audio = AudioSegment.from_file(input_path)

    audio = audio.set_channels(1).set_frame_rate(16000)

    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    """Split audio into approximately 10-minute chunks using silence detection."""

    audio = AudioSegment.from_wav(wav_path)

    chunk_ms = chunk_minutes * 60 * 1000

    silence_ranges = detect_silence(
        audio,
        min_silence_len=1000,
        silence_thresh=-40,
        seek_step=100
    )

    chunks = []

    start = 0

    base_name = os.path.splitext(wav_path)[0]

    while start < len(audio):

        end = min(start + chunk_ms, len(audio))

        possible_splits = [
            (silence_start + silence_end) // 2
            for silence_start, silence_end in silence_ranges
            if start + chunk_ms * 0.8
            <= (silence_start + silence_end) // 2
            <= end
        ]

        if possible_splits:
            end = possible_splits[-1]

        chunk = audio[start:end]

        chunk_path = f"{base_name}_chunk_{len(chunks)}.wav"

        chunk.export(chunk_path, format="wav")

        chunks.append(chunk_path)

        start = end

    return chunks


def process_input(source: str) -> list:
    """Process YouTube URLs or uploaded local audio/video files."""

    if source.startswith(("http://", "https://")):

        print("Detected YouTube URL. Downloading audio...")

        wav_path = download_youtube_audio(source)

    else:

        print("Detected local file. Converting to WAV...")

        wav_path = convert_to_wav(source)

    print("Chunking audio...")

    chunks = chunk_audio(wav_path)

    print(f"Audio ready — {len(chunks)} chunk(s) created.")

    return chunks
