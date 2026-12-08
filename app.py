
import streamlit as st
import torch
import numpy as np
import pandas as pd
import tempfile
import os
import sys
import time

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from faster_whisper import WhisperModel

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / "src"))

from grammar_scoring_engine import GrammarScoringModel, AudioDataset

load_dotenv(BASE_DIR / ".env")

MODEL_PATH = BASE_DIR / "best_model.pth"

# --------------------------------------------------
# STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Multilingual Grammar Scoring AI",
    page_icon="🎤",
    layout="centered"
)

st.title("🎤 AI Multilingual Grammar Scoring System")

st.write(
    "Upload your audio to detect its language, "
    "transcribe speech, identify grammar mistakes "
    "and receive corrections."
)

# --------------------------------------------------
# GET GEMINI API KEY
# --------------------------------------------------

def get_gemini_api_key():

    # First check local .env file
    api_key = os.getenv("GEMINI_API_KEY")

    # If not found, check Streamlit secrets
    if not api_key:
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            api_key = None

    return api_key


# --------------------------------------------------
# LOAD WHISPER MODEL
# --------------------------------------------------

@st.cache_resource
def load_whisper():

    return WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8"
    )


# --------------------------------------------------
# LOAD GRAMMAR SCORING MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = GrammarScoringModel(
        input_channels=32
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu"
    )

    model.load_state_dict(checkpoint)
    model.eval()

    return model


# --------------------------------------------------
# GEMINI GRAMMAR CORRECTION
# --------------------------------------------------

def correct_grammar(text, language_code):

    api_key = get_gemini_api_key()

    if not api_key:
        raise ValueError(
            "Gemini API key not found. "
            "Please check your .env file or Streamlit secrets."
        )

    prompt = f"""
You are a professional multilingual grammar evaluator.

Detected language: {language_code}

Analyze this speech transcription:
{text}

Evaluate ONLY grammatical correctness.
Do not evaluate pronunciation, accent, audio quality, fluency, or speaking speed.

SCORING RULES:
5.0 = Grammatically correct.
4.5 = One very minor grammar mistake.
4.0 = A few minor grammar mistakes.
3.5 = Several noticeable grammar mistakes.
3.0 = Multiple grammar mistakes.
2.0 = Frequent serious grammar mistakes.
1.0 = Very poor grammatical correctness.

IMPORTANT:
- A single small grammar mistake must not receive a very low score.
- Do not penalize correct sentences.
- Consider the number and seriousness of mistakes.
- Do not invent mistakes.
- Evaluate in the detected language.

Return exactly this format:

CORRECTED TEXT:
[Corrected sentence in the same language]

GRAMMAR MISTAKES:
[List actual mistakes, or "No grammar mistakes found."]

EXPLANATION:
[Brief explanation in English]

GRAMMAR SCORE:
[A number from 1.0 to 5.0]

REASON:
[One short explanation for the score]
"""


    last_error = None

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=120000
        )
    )

    try:

        for attempt in range(5):

            try:

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=350
                    )
                )

                if not response.text:
                    raise ValueError(
                        "Gemini returned an empty response."
                    )

                return response.text

            except Exception as e:

                last_error = e

                error_message = str(e).upper()

                is_temporary_error = any(
                    error in error_message
                    for error in [
                        "503",
                        "UNAVAILABLE",
                        "429",
                        "RESOURCE_EXHAUSTED",
                        "504",
                        "DEADLINE_EXCEEDED",
                        "500",
                        "INTERNAL",
                        "502",
                        "408",
                        "TIMEOUT"
                    ]
                )

                if not is_temporary_error:
                    break

                if attempt == 4:
                    break

                wait_time = min(
                    5 * (2 ** attempt),
                    60
                )

                st.warning(
                    f"Gemini is temporarily unavailable. "
                    f"Retrying in {wait_time} seconds "
                    f"(Attempt {attempt + 2}/5)..."
                )

                time.sleep(wait_time)

        raise RuntimeError(
            f"Gemini grammar checking failed after retries: "
            f"{last_error}"
        )

    finally:

        client.close()


# --------------------------------------------------
# AUDIO UPLOAD
# --------------------------------------------------

audio_file = st.file_uploader(
    "Upload your audio recording",
    type=["wav", "mp3", "m4a"]
)

if audio_file is not None:

    st.audio(audio_file)

    if st.button(
        "Analyse Audio",
        type="primary"
    ):

        temp_path = None

        try:

            # SAVE AUDIO TEMPORARILY

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=Path(audio_file.name).suffix
            ) as temp_file:

                temp_file.write(
                    audio_file.getvalue()
                )

                temp_path = Path(temp_file.name)

            # SPEECH RECOGNITION

            with st.spinner(
                "Detecting language and transcribing audio..."
            ):

                whisper = load_whisper()

                segments, info = whisper.transcribe(
                    str(temp_path),
                    beam_size=5
                )

                transcription = " ".join(
                    segment.text.strip()
                    for segment in segments
                ).strip()

            if not transcription:

                st.error(
                    "No speech detected in this audio."
                )

            else:

                # LANGUAGE DETECTION

                language_code = info.language

                st.subheader(
                    "1. Language Detection"
                )

                st.success(
                    f"Detected language: {language_code}"
                )

                st.write(
                    f"Language confidence: "
                    f"{info.language_probability:.2%}"
                )

                if info.language_probability < 0.60:

                    st.warning(
                        "Language detection confidence is low. "
                        "Please verify the detected language."
                    )

                # ORIGINAL TRANSCRIPTION

                st.subheader(
                    "2. Original Transcription"
                )

                st.write(transcription)

                # GEMINI GRAMMAR CORRECTION

                with st.spinner(
                    "Checking grammar using Gemini AI..."
                ):

                    correction = correct_grammar(
                        transcription,
                        language_code
                    )

                st.subheader(
                    "3. Grammar Correction"
                )

                st.markdown(correction)

                # GRAMMAR SCORING

                st.subheader(
                    "4. Grammar Score"
                )

                with st.spinner(
                    "Calculating estimated audio score..."
                ):

                    dataset = AudioDataset(
                        df=pd.DataFrame({
                            "filename": [temp_path.name]
                        }),
                        audio_dir=str(temp_path.parent)
                    )

                    features, _ = dataset[0]

                    model = load_model()

                    with torch.no_grad():

                        prediction = model(
                            features.unsqueeze(0)
                        ).item()

                    score = float(
                        np.clip(prediction, 1, 5)
                    )

                st.metric(
                    "Estimated Audio Score",
                    f"{score:.2f} / 5"
                )

                st.info(
                    "The existing scoring model was trained "
                    "on English data. Its score is not validated "
                    "for other languages. Grammar correction "
                    "is performed separately using Gemini AI."
                )

                st.success(
                    "Audio analysis completed successfully!"
                )

        except Exception as e:

            st.error(
                f"Analysis failed: {e}"
            )

        finally:

            if temp_path is not None and temp_path.exists():

                temp_path.unlink()
