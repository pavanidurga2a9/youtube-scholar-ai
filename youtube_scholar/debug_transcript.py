from youtube_transcript_api import YouTubeTranscriptApi
import sys

print("Python executable:", sys.executable)
try:
    print("Class dir:", dir(YouTubeTranscriptApi))
    print("Has get_transcript:", hasattr(YouTubeTranscriptApi, 'get_transcript'))
    # Try fetching a simple transcript
    YouTubeTranscriptApi.get_transcript("e_vyfzNtyIM", languages=['en', 'en-US'])
    print("Transcript fetched successfully!")
except Exception as e:
    print("Error:", e)
