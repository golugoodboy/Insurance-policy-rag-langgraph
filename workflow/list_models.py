import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load .env from the same directory
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

api_key = os.getenv("GOOGLE_API_KEY")
print(f"API Key found (starts with): {api_key[:10]}..." if api_key else "No API Key found")

if api_key:
    genai.configure(api_key=api_key)
    print("\nAvailable models:")
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(m.name)
    except Exception as e:
        print(f"Error listing models: {e}")
else:
    print("Please set GOOGLE_API_KEY in .env")
