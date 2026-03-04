# AI YouTube Scholar 🎓

A local Retrieval-Augmented Generation (RAG) tool that lets you chat with YouTube videos using Google Gemini.

## Features
- **Video Transcript Extraction**: Automatically fetches captions from YouTube videos.
- **Semantic Search**: Text chunks are embedded and stored in a local ChromaDB vector database.
- **AI QA**: Uses Gemini 1.5 Flash to answer questions based *strictly* on the video content.
- **Free Tier Friendly**: Built to work within the free limits of Gemini API.

## Prerequisites
- Python 3.8+
- A Google Gemini API Key (Get it [here](https://aistudio.google.com/app/apikey))

## Setup & Installation

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Set Environment Variable**
   Create a `.env` file in this directory and add your key:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```
   *Alternatively, you can enter the key in the sidebar when the app runs.*

## Running the App

Run the Streamlit application:
```bash
streamlit run app.py
```

The app will open in your default browser (usually at `http://localhost:8501`).

## How it Works
1. **Paste URL**: Input a YouTube video link.
2. **Analyze**: The app downloads the transcript, chunks it, and creates vector embeddings.
3. **Ask**: Query the content. The system retrieves relevant chunks and uses the LLM to generate an answer.
