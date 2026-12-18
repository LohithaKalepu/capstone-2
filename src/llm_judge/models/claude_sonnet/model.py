
"""Claude Sonnet 5.5 (Anthropic). Everything specific to this model lives in this folder.

Needs:  py -3.11 -m pip install anthropic
Key:    put your key in key.txt in THIS folder (or set ANTHROPIC_API_KEY). 
Results are written to the results/ folder next to this file.
"""
import os
from pathlib import Path

# Keep output files and optional API key beside this model adapter.
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
KEY_FILE = HERE / "key.txt"
KEY_ENV = "ANTHROPIC_API_KEY"

# Claude request settings shared by all calls.
MODEL_ID = "claude-sonnet-5-5"
REQUESTS_PER_MINUTE = 60             # set to your tier's limit (or a bit below)
MAX_OUTPUT_TOKENS = 400
# No temperature setting: the SDK/model rejected temperature=0 in earlier tests, so default sampling is used.


# Read the API key from the environment first, then key.txt.
def _load_key():
    key = os.environ.get(KEY_ENV, "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"No API key. Put it in {KEY_FILE} or set {KEY_ENV}.")
    return key


# Create an authenticated client and return a callable for run.py.
def make_caller():
    import anthropic
    client = anthropic.Anthropic(api_key=_load_key())

    # Send one prompt to Claude and collect its response and usage.
    def call(prompt):
        r = client.messages.create(model=MODEL_ID, max_tokens=MAX_OUTPUT_TOKENS,
                                   messages=[{"role": "user", "content": prompt}])
        # Reject truncated responses rather than treating them as valid JSON.
        if r.stop_reason == "max_tokens":
            raise ValueError("Response truncated (raise MAX_OUTPUT_TOKENS).")
        text = "".join(b.text for b in r.content if b.type == "text")
        # Return text, token counts, and model version to the experiment runner.
        return {"text": text, "input_tokens": r.usage.input_tokens,
                "output_tokens": r.usage.output_tokens, "model_version": r.model}
    return call
