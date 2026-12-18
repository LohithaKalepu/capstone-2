
"""GPT Luna (OpenAI, Responses API). Everything specific to this model lives in this folder.

Needs:  py -3.11 -m pip install openai
Key:    put your key in key.txt in THIS folder (or set OPENAI_API_KEY).
Results are written to the results/ folder next to this file.
"""

import os
from pathlib import Path

# Paths for this model's results and optional API key.
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
KEY_FILE = HERE / "key.txt"
KEY_ENV = "OPENAI_API_KEY"

# Model and request settings for the OpenAI Responses API.
MODEL_ID = "gpt-6-luna"              # confirm the exact ID on your OpenAI dashboard
REQUESTS_PER_MINUTE = 20             # set to your tier's limit (or a bit below)
REASONING_EFFORT = "low"             # "none" | "low" | "medium" | "high" ... ("" = model default). Reasoning tokens are billed as output.
MAX_OUTPUT_TOKENS = 1000             # reasoning tokens count toward this


# Look for an API key in the environment, then key.txt.
def _load_key():
    key = os.environ.get(KEY_ENV, "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"No API key. Put it in {KEY_FILE} or set {KEY_ENV}.")
    return key


# Build the API client and return a function that accepts one prompt.
def make_caller():
    from openai import OpenAI
    client = OpenAI(api_key=_load_key())

    # Prepare a request with the selected model and token limit.
    def call(prompt):
        kwargs = {"model": MODEL_ID, "input": prompt, "max_output_tokens": MAX_OUTPUT_TOKENS}
        # Include reasoning effort only when configured.
        if REASONING_EFFORT:
            kwargs["reasoning"] = {"effort": REASONING_EFFORT}
        r = client.responses.create(**kwargs)
        # Reject incomplete responses instead of saving partial output.
        if getattr(r, "status", "completed") == "incomplete":
            raise ValueError("Response incomplete (raise MAX_OUTPUT_TOKENS; reasoning tokens count).")
        # Return the generated text, recorded token counts, and model ID.
        u = getattr(r, "usage", None)
        return {"text": getattr(r, "output_text", "") or "",
                "input_tokens": getattr(u, "input_tokens", 0) or 0,
                "output_tokens": getattr(u, "output_tokens", 0) or 0,
                "model_version": getattr(r, "model", MODEL_ID)}
    return call
