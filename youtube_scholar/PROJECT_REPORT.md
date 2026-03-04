# AI YouTube Scholar: Technical Project Walkthrough

This document outlines the complete technical workflow of the **AI YouTube Scholar** application. You can use this content for your presentation slides (PPT) or project report.

---

## 1. Project Overview
**Goal**: To build a "Retrieval-Augmented Generation" (RAG) system that allows users to chat with any YouTube video.
**Core Tech**: streamli (UI), ChromaDB (Vector Search), SentenceTransformers (Local Embeddings), Google Gemini (LLM Answer Generation).

---

## 2. The RAG Pipeline (Step-by-Step)

The application follows a standard **RAG (Retrieval-Augmented Generation)** architecture. Here is exactly what happens when you run the app:

### Step 1: Transcript Extraction (Data Ingestion)
*   **Action**: The user pastes a YouTube URL.
*   **Logic**:
    1.  The app first tries the official `youtube_transcript_api` to fetch subtitles.
    2.  **Fallback Mechanism**: If YouTube blocks the request (Error 429), the app automatically switches to `yt-dlp` (a robust media tool) to extract extraction metadata and parse the subtitles manually.
*   **Result**: We get a clean, continuous string of text containing everything said in the video.

### Step 2: Text Chunking
*   **Action**: The long transcript is split into smaller pieces.
*   **Configuration**:
    *   **Chunk Size**: 4000 characters (Large chunks to preserve context).
    *   **Overlap**: 500 characters (Ensures sentences aren't cut off awkwardly).
*   **Why?**: LLMs cannot read an infinite amount of text. Searching through small "chunks" is more accurate than searching one massive file.

### Step 3: Vector Embedding (The "Brain")
*   **Action**: Converting text into numbers.
*   **Model Used**: `sentence-transformers/all-MiniLM-L6-v2` (Running Locally).
*   **Technical Detail**: Every chunk of text is converted into a 384-dimensional vector array.
*   **Optimization**:
    *   We moved from Google's Embedding API to a **Local Model**.
    *   **Benefit**: 100% Free, unlimited usage, no "Quota Exceeded" errors, and privacy-preserving.

### Step 4: Vector Storage
*   **Action**: Storing the embeddings.
*   **Database**: `ChromaDB` (Persistent Client).
*   **Logic**: The vectors are saved to a local folder (`./chroma_db`). This acts as a "Search Engine" specific to this video.

### Step 5: Semantic Retrieval
*   **Action**: The user asks a question (e.g., "What is Gen AI?").
*   **Logic**:
    1.  The question is embedded using the same Local Model (`all-MiniLM-L6-v2`).
    2.  `ChromaDB` performs a **Cosine Similarity Search**.
    3.  It finds the **Top 5** transcript chunks that are mathematically closest in meaning to the user's question.

### Step 6: Augmented Generation (The Answer)
*   **Action**: Generating the final response.
*   **Model**: Google Gemini 1.5 Flash (via API).
*   **Dynamic Discovery**:
    *   The app asks Google's API: "Which models are available for this key?"
    *   It automatically selects the best available generative model (Flash/Pro).
*   **Prompt Engineering**: We construct a strict prompt:
    ```
    "You are an AI Scholar. Answer the QUESTION using ONLY the provided CONTEXT."
    ```
*   **Result**: The LLM generates an accurate, hallucination-free answer based on the video's actual content.

---

## 3. Key Challenges & Solutions

| Challenge | Solution Implemented |
| :--- | :--- |
| **YouTube Blocking Transcripts** | Implemented a dual-engine fetcher (`youtube-transcript-api` + `yt-dlp` fallback). |
| **API Rate Limits (429 Errors)** | Switched embeddings to **Offline/Local** model (`SentenceTransformers`). |
| **Model Availability** | Added **Dynamic Model Discovery** to find the correct Gemini model name automatically. |

---

## 4. Technology Stack (For PPT)

*   **Frontend**: Streamlit (Python)
*   **LLM**: Google Gemini 1.5 Flash (Free Tier)
*   **Embeddings**: HuggingFace `all-MiniLM-L6-v2` (Local CPU)
*   **Database**: ChromaDB (Vector Store)
*   **Data Source**: YouTube (Transcript API + yt-dlp)
