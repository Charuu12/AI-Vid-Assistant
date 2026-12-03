"""FastAPI backend for AI Video Assistant."""

import os
import shutil
import tempfile
import threading
import uuid
import traceback

from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_insights
from core.rag_engine import build_rag_chain, ask_question


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="AI Video Assistant")

STEPS = ["audio", "transcript", "title", "summary", "extract", "rag"]

JOBS: dict[str, dict] = {}

SUPPORTED_LANGUAGES = ["english", "hindi", "hinglish"]

SUPPORTED_MODES = ["video", "meeting"]

# Allow only one analysis job at a time
PROCESSING_LOCK = threading.Lock()


# ==========================================
# TEMPORARY FILE CLEANUP
# ==========================================

def cleanup_files(source: str, chunks: Optional[list] = None):

    """Delete temporary uploads, audio files and generated chunks."""

    try:

        # Delete generated audio chunks
        if chunks:

            for chunk_path in chunks:

                if os.path.exists(chunk_path):
                    os.remove(chunk_path)

        # Delete uploaded temporary directory
        if source:

            source_dir = os.path.dirname(source)

            if os.path.basename(source_dir).startswith("ava_"):

                shutil.rmtree(source_dir, ignore_errors=True)

        # Delete downloaded or converted base audio
        if chunks:

            first_chunk = chunks[0]

            base_audio = (
                first_chunk.rsplit("_chunk_", 1)[0] + ".wav"
            )

            if os.path.exists(base_audio):
                os.remove(base_audio)

    except Exception:

        traceback.print_exc()


# ==========================================
# BACKGROUND PROCESSING
# ==========================================

def run_job(job_id: str, source: str, language: str, mode: str):

    job = JOBS[job_id]

    def mark(key: str, state: str):
        job["steps"][key] = state

    current = None
    chunks = []

    try:

        # STEP 1: AUDIO PROCESSING

        current = "audio"
        mark(current, "active")

        chunks = process_input(source)

        mark(current, "done")

        # STEP 2: TRANSCRIPTION

        current = "transcript"
        mark(current, "active")

        transcript = transcribe_all(chunks, language)

        if not transcript or not transcript.strip():

            raise ValueError(
                "No speech could be detected in the audio."
            )

        mark(current, "done")

        # STEP 3: TITLE GENERATION

        current = "title"
        mark(current, "active")

        title = generate_title(transcript)

        mark(current, "done")

        # STEP 4: SUMMARIZATION

        current = "summary"
        mark(current, "active")

        summary = summarize(transcript)

        mark(current, "done")

        # STEP 5: MEETING INSIGHTS

        insights = {
            "action_items": [],
            "key_decisions": [],
            "open_questions": []
        }

        if mode == "meeting":

            current = "extract"
            mark(current, "active")

            insights = extract_insights(transcript)

            mark(current, "done")

        else:

            mark("extract", "skipped")

        # STEP 6: RAG PIPELINE

        current = "rag"
        mark(current, "active")

        rag_chain = build_rag_chain(transcript)

        job["rag_chain"] = rag_chain

        mark(current, "done")

        # STORE RESULTS

        job["result"] = {
            "mode": mode,
            "title": title,
            "transcript": transcript,
            "summary": summary,
            "action_items": insights.get("action_items", []),
            "key_decisions": insights.get("key_decisions", []),
            "open_questions": insights.get("open_questions", [])
        }

        job["status"] = "done"

    except Exception as e:

        traceback.print_exc()

        if current:
            mark(current, "error")

        job["status"] = "error"
        job["error"] = str(e)

    finally:

        # Cleanup temporary files
        cleanup_files(source, chunks)

        # Allow the next analysis job
        PROCESSING_LOCK.release()


# ==========================================
# ANALYZE ENDPOINT
# ==========================================

@app.post("/api/analyze")
def analyze(
    source: str = Form(""),
    language: str = Form("english"),
    mode: str = Form(...),
    file: Optional[UploadFile] = File(None),
):

    source = source.strip()
    language = language.lower().strip()
    mode = mode.lower().strip()

    # Validate analysis mode

    if mode not in SUPPORTED_MODES:

        raise HTTPException(
            status_code=400,
            detail="Please select either General Video or Meeting mode."
        )

    # Validate transcription language

    if language not in SUPPORTED_LANGUAGES:

        raise HTTPException(
            status_code=400,
            detail="Please select English, Hindi or Hinglish."
        )

    # Handle uploaded file

    if file and file.filename:

        tmp_dir = tempfile.mkdtemp(prefix="ava_")

        path = os.path.join(
            tmp_dir,
            os.path.basename(file.filename)
        )

        try:

            with open(path, "wb") as out:
                shutil.copyfileobj(file.file, out)

            source = path

        except Exception:

            shutil.rmtree(tmp_dir, ignore_errors=True)

            raise HTTPException(
                status_code=500,
                detail="Could not save the uploaded file."
            )

    # Validate input

    if not source:

        raise HTTPException(
            status_code=400,
            detail="Provide a YouTube URL or upload a file."
        )

    if not source.startswith(("http://", "https://")):

        if not os.path.isfile(source):

            raise HTTPException(
                status_code=400,
                detail="Uploaded file could not be found."
            )

    # Restrict concurrent processing

    if not PROCESSING_LOCK.acquire(blocking=False):

        # Remove uploaded temporary files if rejected
        if file and file.filename:

            shutil.rmtree(
                os.path.dirname(source),
                ignore_errors=True
            )

        raise HTTPException(
            status_code=429,
            detail="Another analysis is currently running. Please try again later."
        )

    # Create job

    job_id = uuid.uuid4().hex

    JOBS[job_id] = {
        "status": "running",
        "mode": mode,
        "steps": {
            k: "pending" for k in STEPS
        },
        "result": None,
        "error": None,
        "rag_chain": None,
    }

    # Start background processing

    try:

        thread = threading.Thread(
            target=run_job,
            args=(job_id, source, language, mode),
            daemon=True
        )

        thread.start()

    except Exception:

        PROCESSING_LOCK.release()

        JOBS.pop(job_id, None)

        cleanup_files(source)

        raise HTTPException(
            status_code=500,
            detail="Could not start the analysis job."
        )

    return {
        "job_id": job_id,
        "mode": mode,
        "status": "running"
    }


# ==========================================
# JOB STATUS ENDPOINT
# ==========================================

@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):

    job = JOBS.get(job_id)

    if not job:

        raise HTTPException(
            status_code=404,
            detail="Job not found."
        )

    return {
        "job_id": job_id,
        "mode": job["mode"],
        "status": job["status"],
        "steps": job["steps"],
        "error": job["error"],
        "result": job["result"],
    }


# ==========================================
# CHAT REQUEST MODEL
# ==========================================

class ChatIn(BaseModel):

    job_id: str

    question: str


# ==========================================
# RAG CHAT ENDPOINT
# ==========================================

@app.post("/api/chat")
def chat(body: ChatIn):

    job = JOBS.get(body.job_id)

    if not job or job["status"] != "done" or not job.get("rag_chain"):

        raise HTTPException(
            status_code=404,
            detail="Analysis not found or not finished."
        )

    question = body.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question is empty."
        )

    try:

        answer = ask_question(
            job["rag_chain"],
            question
        )

    except Exception as e:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    return {
        "answer": answer
    }


# ==========================================
# FRONTEND
# ==========================================

app.mount(
    "/",
    StaticFiles(
        directory=str(FRONTEND_DIR),
        html=True
    ),
    name="frontend"
)