import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("No API key found in environment variables.")
else:
    genai.configure(api_key=api_key)
    import json
    models = []
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                models.append(m.name)
        print("MODELS_JSON:", json.dumps(models))
    except Exception as e:
        print(f"Error listing models: {e}")
