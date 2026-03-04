import streamlit as st
import os
import re
import warnings
import google.generativeai as genai
import chromadb
from youtube_transcript_api import YouTubeTranscriptApi
from dotenv import load_dotenv
import requests # Added for yt-dlp fallback
import time # Added for rate limiting
from sentence_transformers import SentenceTransformer


# Suppress Warnings
warnings.filterwarnings("ignore")

import sys
import youtube_transcript_api
from youtube_transcript_api import YouTubeTranscriptApi

# Check internal version or capabilities
if not hasattr(YouTubeTranscriptApi, 'list_transcripts'):
    st.error(f"CRITICAL ERROR: The installed 'youtube-transcript-api' version is incorrect. \n"
             f"You are running python from: {sys.executable}\n"
             f"Please run this app using the virtual environment python:\n"
             f"`.venv\\Scripts\\python.exe -m streamlit run app.py`")
    st.stop()

# Load environment variables
load_dotenv()

# --- Configuration & Setup ---
st.set_page_config(page_title="AI YouTube Scholar", page_icon="🎓", layout="wide")

# Cached resource for embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_embedding_model()

# Persistent ChromaDB Client
# Using a local folder for storage
CHROMA_DATA_PATH = "./chroma_db"
if not os.path.exists(CHROMA_DATA_PATH):
    os.makedirs(CHROMA_DATA_PATH)

client = chromadb.PersistentClient(path=CHROMA_DATA_PATH)

# --- Helper Functions ---

def get_gemini_api_key():
    """Retrieves the Gemini API key from environment or sidebar."""
    api_key = os.getenv("GOOGLE_API_KEY")
    
    # Check if the placeholder or empty
    if api_key == "replace_with_your_api_key_here":
        api_key = None

    with st.sidebar:
        if api_key:
            st.success(f"API Key loaded (ends in ...{api_key[-4:]})")
            if st.checkbox("Change API Key"):
                api_key = None
        
        if not api_key:
            st.warning("⚠️ No valid API key found.")
            st.markdown("Get one [here](https://aistudio.google.com/app/apikey).")
            input_key = st.text_input("Enter Gemini API Key:", type="password")
            if input_key:
                api_key = input_key
                os.environ["GOOGLE_API_KEY"] = api_key # Update env for this session
    return api_key

def extract_video_id(url):
    """Extracts the YouTube video ID from a URL."""
    # Pattern for standard and short URLs
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    if match:
        return match.group(1)
    return None

import yt_dlp
import json

def get_transcript_text(video_id):
    """Fetches transcript using youtube-transcript-api, falling back to yt-dlp."""
    # Method 1: Try youtube-transcript-api
    try:
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        transcript = None
        
        try:
            transcript = transcript_list.find_transcript(['en', 'en-US'])
        except:
            try:
                transcript = transcript_list.find_generated_transcript(['en', 'en-US'])
            except:
                pass
        
        if transcript:
            transcript_data = transcript.fetch()
            return " ".join([item['text'] for item in transcript_data])
            
    except Exception as e:
        print(f"Primary transcript method failed: {e}")

    # Method 2: Fallback to yt-dlp (more robust against 429s)
    try:
        url = f"https://www.youtube.com/watch?v={video_id}"
        ydl_opts = {
            'skip_download': True,
            'writeautomaticsub': True,
            'writesubtitles': True,
            'subtitleslangs': ['en'],
            'quiet': True,
            'no_warnings': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            
            # check for manual subtitles
            subtitles = info.get('subtitles', {})
            manual_subs = subtitles.get('en') 
            
            # check for automatic captions
            automatic_captions = info.get('automatic_captions', {})
            auto_subs = automatic_captions.get('en')
            
            final_subs = manual_subs or auto_subs
            
            if not final_subs:
                st.error("No English transcript found (even with fallback).")
                return None
                
            # We need to download the subtitle content. yt-dlp usually writes to file.
            # But we can simulate it or just use the url if available.
            # The 'url' in the subtitle entry is a direct link to the closed caption file (json3, vtt, etc).
            # Let's pick the JSON3 format if available for easier parsing, or VTT.
            
            sub_url = None
            for fmt in final_subs:
                if fmt['ext'] == 'json3':
                    sub_url = fmt['url']
                    break
                if fmt['ext'] == 'vtt': # backup
                    sub_url = fmt['url']
            
            if not sub_url:
                 # Just take the first one
                 sub_url = final_subs[0]['url']
            
            # Fetch the subtitle content
            import requests
            response = requests.get(sub_url)
            
            if 'json3' in sub_url or 'json' in sub_url:
                try:
                    data = response.json()
                    events = data.get('events', [])
                    text = []
                    for event in events:
                        segs = event.get('segs', [])
                        for seg in segs:
                            utf8 = seg.get('utf8', '')
                            if utf8 and utf8 != '\n':
                                text.append(utf8)
                    return " ".join(text)
                except:
                    pass # parsing failed, try as plain text

            # Fallback for VTT or other text based
            # Simple cleanup for VTT: remove timestamps and metadata
            raw_text = response.text
            lines = raw_text.splitlines()
            clean_lines = []
            for line in lines:
                if '-->' in line: continue
                if line.strip() == '': continue
                if line.strip().isdigit(): continue # sequence numbers
                if line.startswith('WEBVTT'): continue
                if line.startswith('NOTE'): continue
                clean_lines.append(line.strip())
            
            return " ".join(list(dict.fromkeys(clean_lines))) # remove consecutive duplicates if any? No, let's just join.
            
    except Exception as e:
        st.error(f"Error fetching transcript (Fallback failed): {e}")
        return None

def chunk_text(text, chunk_size=4000, overlap=500):
    """Splits text into larger overlapping chunks to minimize API calls."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

def generate_embedding(text):
    """Generates an embedding for a given text using local SentenceTransformer."""
    try:
        # Returns a numpy array, convert to list for Chroma
        embedding = embedding_model.encode(text).tolist()
        return embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return []

def query_embedding(text):
    """Generates an embedding for a query (question)."""
    try:
        embedding = embedding_model.encode(text).tolist()
        return embedding
    except Exception as e:
        print(f"Error generating query embedding: {e}")
        return []

def store_in_chroma(chunks, video_id):
    """Stores text chunks and their embeddings in ChromaDB - Local & Fast!"""
    # Create a unique collection name for this video
    clean_video_id = re.sub(r'[^a-zA-Z0-9]', '', video_id).lower()
    collection_name = f"vid_{clean_video_id}"

    # Delete existing collection if it exists to start fresh
    try:
        client.delete_collection(name=collection_name)
    except Exception: 
        pass 

    # Create new collection
    collection = client.create_collection(name=collection_name)

    # Generate embeddings and prepare data
    valid_chunks = []
    valid_embeddings = []
    valid_ids = []
    
    # Simple loop with progress bar
    progress_bar = st.progress(0, text="Generating embeddings locally (Fast & Free)...")
    
    for i, chunk in enumerate(chunks):
        emb = generate_embedding(chunk)
        if emb:
            valid_chunks.append(chunk)
            valid_embeddings.append(emb)
            valid_ids.append(f"chunk_{i}")
        
        # No sleep needed for local model!
        
        progress_bar.progress((i + 1) / len(chunks))
    
    if not valid_chunks:
        st.error("No valid embeddings were generated.")
        return None

    # Add to Chroma
    collection.add(
        documents=valid_chunks,     # The actual text
        embeddings=valid_embeddings, # The vectors
        ids=valid_ids,              # Unique IDs for chunks
        metadatas=[{"source": "youtube", "video_id": video_id} for _ in valid_chunks]
    )
    
    return collection

def get_answer(question, collection_name):
    """Retrieves relevant context and asks Gemini to answer."""
    # 1. Embed Question
    q_embed = query_embedding(question)
    if not q_embed:
        return "Error generating question embedding."

    # 2. Retrieve from Chroma
    try:
        collection = client.get_collection(name=collection_name)
        results = collection.query(
            query_embeddings=[q_embed],
            n_results=5 # Top 5 relevant chunks
        )
    except Exception as e:
        return f"Error retrieving from database: {e}"
    
    # 3. Construct Context from retrieved documents
    if not results['documents'] or not results['documents'][0]:
        return "No relevant context found in the video transcript."
        
    retrieved_chunks = results['documents'][0]
    context = "\n\n".join(retrieved_chunks)
    
    # 4. Prompt Engineering
    prompt = f"""
    You are an AI YouTube Scholar. Answer the question specifically based on the provided video transcript context.
    If the answer is not in the context, say "I cannot find the answer in the video."
    
    CONTEXT:
    {context}
    
    QUESTION:
    {question}
    
    ANSWER:
    """
    
    # 5. Generate Answer - DYNAMIC DISCOVERY
    # List all models available to this key and try the first one that supports 'generateContent'
    
    available_models = []
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                available_models.append(m.name)
    except Exception as e:
        return f"Error listing models: {e}"
    
    if not available_models:
        return "No generative models found for this API Key. Check region availability."
        
    last_error = None
    
    # Prioritize standard models if in list, otherwise try all
    priority_order = [m for m in available_models if "flash" in m or "pro" in m]
    other_models = [m for m in available_models if m not in priority_order]
    
    models_to_try = priority_order + other_models
    
    for model_name in models_to_try:
        try:
            # IMPORTANT: The library sometimes wants 'models/' prefix, sometimes not.
            # list_models() returns with prefix. GenerativeModel usually handles it.
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            last_error = e
            continue
            
    return f"Error using available models ({len(models_to_try)} tried). Last error: {last_error}"

# --- Main App CLI ---

def main():
    st.title("🎓 AI YouTube Scholar")
    st.markdown("Retrieval-Augmented Generation (RAG) using **Gemini 1.5 Flash** & **ChromaDB**.")

    # 1. API Key Check
    api_key = get_gemini_api_key()
    if not api_key:
        st.info("Please provide a Google API Key to proceed.")
        st.stop()
    
    # Configure GenAI
    genai.configure(api_key=api_key)

    # 2. User Input
    url = st.text_input("Paste YouTube Video URL:", placeholder="https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    if url:
        video_id = extract_video_id(url)
        if not video_id:
            st.error("Invalid YouTube URL.")
        else:
            # Initialize session state variables if they don't exist
            if 'current_video_id' not in st.session_state:
                st.session_state.current_video_id = None
                st.session_state.collection_name = None
            
            # Logic: If video ID changed, we need a button to process it
            # If video ID is same as 'current', we show the chat interface
            
            if st.session_state.current_video_id != video_id:
                if st.button("Analyze Video"):
                    with st.spinner("Fetching Transcript..."):
                        transcript_text = get_transcript_text(video_id)
                    
                    if transcript_text:
                        with st.spinner("Chunking & Embedding (this interacts with Gemini API)..."):
                            chunks = chunk_text(transcript_text)
                            # Store in Chroma
                            collection = store_in_chroma(chunks, video_id)
                            
                            if collection:
                                # Save state
                                st.session_state.current_video_id = video_id
                                st.session_state.collection_name = collection.name
                                st.success("Video processed! You can now ask questions below.")
                                st.rerun() # Refresh to update the UI
            else:
                st.success("Video is ready for questions!")
            
            # 3. Question Answering Interface (Only show if video is processed)
            if st.session_state.current_video_id == video_id:
                st.divider()
                st.subheader("Ask a Question")
                question = st.text_input("What would you like to know about the video?")
                
                if st.button("Get Answer"):
                   if question:
                        with st.spinner("Thinking..."):
                            answer = get_answer(question, st.session_state.collection_name)
                            st.markdown("### Answer:")
                            st.write(answer)

if __name__ == "__main__":
    main()
