
import streamlit as st
from google import genai
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    print("API KEY NOT FOUND")
    raise SystemExit

print("API KEY FOUND")

client = genai.Client(
    api_key=api_key,
    http_options={
        "timeout": 30000
    }
)

try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Correct this sentence: He go to school."
    )

    print("\nGEMINI RESPONSE:")
    print(response.text)

except Exception as e:
    print("\nGEMINI ERROR:")
    print(repr(e))

finally:
    client.close()
