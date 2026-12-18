
"""Gemini 3.5 Flash-Lite. Everything specific to this model lives in this folder.

Needs:  py -3.11 -m pip install google-genai
Key:    put your key in key.txt in THIS folder (or set GEMINI_API_KEY).
Results are written to the results/ folder next to this file.
"""
import os
from pathlib import Path

# Paths for this model's output folder and optional API key.
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
KEY_FILE = HERE / "key.txt"
KEY_ENV = "GEMINI_API_KEY"

# Gemini model and request limits.
MODEL_ID = "gemini-3.5-flash-lite"   # confirm the exact ID you have access to
REQUESTS_PER_MINUTE = 10             # set to your tier's limit (or a bit below)
TEMPERATURE = 0


# Prefer an environment variable; otherwise read the local key file.
def _load_key():
    key = os.environ.get(KEY_ENV, "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"No API key. Put it in {KEY_FILE} or set {KEY_ENV}.")
    return key


# Set up the Gemini client and provide the caller used by run.py.
def make_caller():
    """Return call(prompt) -> {text, input_tokens, output_tokens, model_version}."""
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=_load_key())

    # Request a JSON response with deterministic temperature setting.
    def call(prompt):
        config = types.GenerateContentConfig(response_mime_type="application/json", temperature=TEMPERATURE)
        r = client.models.generate_content(model=MODEL_ID, contents=prompt, config=config)
        # Record token usage and the exact model version with the response.
        u = getattr(r, "usage_metadata", None)
        return {"text": r.text or "",
                "input_tokens": getattr(u, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(u, "candidates_token_count", 0) or 0,
                "model_version": getattr(r, "model_version", MODEL_ID)}
    return call
