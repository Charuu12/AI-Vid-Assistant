# AI Vid Assistant 🎥

An AI-powered video and meeting assistant that transforms audio/video content into searchable knowledge. Generate summaries, extract meeting insights, and ask questions about your recordings using Retrieval-Augmented Generation (RAG). The pipeline uses a Cross-Encoder Reranker to improve retrieval relevance and deliver more contextually accurate answers, and is evaluated with DeepEval across retrieval, generation, and end-to-end performance.

**Live Demo:** https://ai-vid-assistant.onrender.com/

---

## ✨ Features

- **Multiple Input Sources:** Upload local audio and video files.
- **Audio Processing:** Extract, convert, compress, and split audio into smaller MP3 chunks.
- **Speech-to-Text:** English transcription using Faster-Whisper and Hinglish transcription using Sarvam AI (Saaras).
- **AI Summarization:** Generate structured summaries of lengthy recordings.
- **Meeting Intelligence:** Extract action items, key decisions, and open questions.
- **RAG-Based Q&A:** Ask questions and receive context-aware answers grounded in the recording.
- **Evaluated Quality:** RAG pipeline benchmarked with DeepEval (faithfulness, answer relevancy, contextual precision and recall).
- **Dual Modes:**
  - **General Video:** Summarization and interactive Q&A.
  - **Meeting Mode:** Summarization, meeting insights, and interactive Q&A.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Audio Processing | FFmpeg, Pydub |
| Speech Recognition | Faster-Whisper, Sarvam AI |
| LLM | Groq |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | Sentence Embedding Models |
| Evaluation | DeepEval |
| Deployment | Render |

## ⚙️ How It Works

The application follows a multi-stage AI pipeline:

1. **Input Processing:** FastAPI receives uploaded audio/video files.
2. **Audio Extraction:** FFmpeg extracts audio and converts it into mono, 16 kHz WAV.
3. **Chunking & Compression:** Audio is compressed into MP3 and split into smaller chunks to manage file sizes and API upload limits.
4. **Transcription:** Faster-Whisper handles English audio, while Sarvam AI handles Hinglish. Individual transcriptions are merged into one complete transcript.
5. **Summarization:** Groq-powered LLM processes the transcript, using text chunking for longer recordings to generate meaningful summaries.
6. **Meeting Intelligence:** Meeting Mode extracts action items, key decisions, and open questions.
7. **RAG Pipeline:** The transcript is split into overlapping text chunks, converted into embeddings, and stored in ChromaDB.
8. **Question Answering:** Relevant transcript segments are retrieved through semantic similarity search, refined using a Cross-Encoder Reranker, and passed to the LLM to generate context-aware answers.
   
## 🔄 Application Workflow

```text
       Audio / Video Upload
                |
                ▼
       Audio Extraction
                |
                ▼
       WAV Conversion
                |
                ▼
    MP3 Compression & Chunking
                |
                ▼
       Speech Transcription
       (Whisper / Sarvam)
                |
                ▼
       Complete Transcript
                |
          ┌─────┴─────┐
          ▼           ▼
     Summarization   RAG Pipeline
          |           |
          ▼           ▼
     Final Summary  Text Chunking
                      |
                      ▼
                  Embeddings
                      |
                      ▼
                   ChromaDB
                      |
                      ▼
                User Question
                      |
                      ▼
               Similarity Search
                      |
                      ▼
               Cross-Encoder
                 Reranking
                      |
                      ▼
               Relevant Context
                      |
                      ▼
                 LLM Response
```

Meeting Mode additionally includes an insight extraction stage.

## 📊 RAG Evaluation

The RAG system is evaluated with **DeepEval** at three levels: the retriever, the generator, and the complete end-to-end pipeline.

| Stage | Metric | Score |
|---|---|---:|
| Retriever | Contextual Recall | 96.59% |
| Retriever | Contextual Precision (baseline) | 90.28% |
| Retriever | Contextual Precision (with Cross-Encoder Reranker) | **96.02%** |
| Retriever | Median Latency (Baseline) | 9.89 ms |
| Retriever | Median Latency (with Cross-Encoder Reranker) | 262.53 ms |
| Generator | Faithfulness | 100% |
| Generator | Answer Relevancy | 98% |
| End-to-End | Faithfulness | 92.65% |
| End-to-End | Answer Relevancy | 99.6% |

Adding the Cross-Encoder Reranker improved contextual precision by **5.74 percentage points** (90.28% → 96.02%), so the LLM receives more relevant context for answer generation.
This improvement introduces an additional retrieval latency of approximately **253 ms**, reflecting the computational overhead of scoring and reranking candidate chunks. Latency was measured locally and excludes LLM response generation.


⭐ If you find this project interesting, consider giving the repository a star!
