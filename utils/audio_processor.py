import os
import shutil
import subprocess
import glob
import yt_dlp


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DOWNLOAD_DIR = os.path.join(BASE_DIR, "downloads")

os.makedirs(DOWNLOAD_DIR, exist_ok=True)

FFMPEG_PATH = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg")


def check_ffmpeg():

    if not FFMPEG_PATH:
        raise RuntimeError(
            "FFmpeg not found. Install FFmpeg or configure FFMPEG_PATH."
        )


# ==========================================
# YOUTUBE AUDIO DOWNLOAD
# ==========================================

def download_youtube_audio(url: str) -> str:

    check_ffmpeg()

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(id)s.%(ext)s"
    )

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
        "ffmpeg_location": FFMPEG_PATH
    }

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


# ==========================================
# AUDIO CONVERSION
# ==========================================

def convert_to_wav(input_path: str) -> str:
    """Convert audio/video into mono 16kHz WAV using FFmpeg."""

    check_ffmpeg()

    output_path = (
        os.path.splitext(input_path)[0]
        + "_converted.wav"
    )

    command = [
        FFMPEG_PATH,
        "-y",
        "-i", input_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        output_path
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE
    )

    if not os.path.exists(output_path):

        raise RuntimeError("Audio conversion failed.")

    return output_path


# ==========================================
# AUDIO CHUNKING
# ==========================================

def chunk_audio(wav_path: str, chunk_minutes: int = 8) -> list:
    """Split WAV audio into fixed-duration chunks using FFmpeg."""

    check_ffmpeg()

    if not os.path.exists(wav_path):

        raise FileNotFoundError(
            f"Audio file not found: {wav_path}"
        )

    if chunk_minutes <= 0:

        raise ValueError("Chunk duration must be positive.")

    chunk_seconds = chunk_minutes * 60

    base_name = os.path.splitext(wav_path)[0]

    output_pattern = (
        f"{base_name}_chunk_%03d.wav"
    )

    command = [
        FFMPEG_PATH,
        "-y",
        "-i", wav_path,
        "-f", "segment",
        "-segment_time", str(chunk_seconds),
        "-reset_timestamps", "1",
        "-c:a", "pcm_s16le",
        output_pattern
    ]

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE
    )

    chunks = sorted(
        glob.glob(f"{base_name}_chunk_*.wav")
    )

    if not chunks:

        raise RuntimeError(
            "FFmpeg failed to create audio chunks."
        )

    return chunks


# ==========================================
# MAIN INPUT PROCESSING
# ==========================================

def process_input(source: str) -> list:
    """Process YouTube URLs or uploaded local audio/video files."""

    check_ffmpeg()

    if source.startswith(("http://", "https://")):

        print("Detected YouTube URL. Downloading audio...")

        wav_path = download_youtube_audio(source)

    else:

        print("Detected local file. Converting to WAV...")

        wav_path = convert_to_wav(source)

    print("Splitting audio into 8-minute chunks...")

    chunks = chunk_audio(
        wav_path,
        chunk_minutes=8
    )

    print(
        f"Audio ready — {len(chunks)} chunk(s) created."
    )

    return chunks