# src/pipeline/reply_generator.py
#
# Generates a safe, constructive reply to a potentially toxic comment.
#
# Strategy (tries each in order until one works):
#   1. HuggingFace Inference API — Mistral-7B-Instruct (needs HF_API_TOKEN)
#   2. HuggingFace Inference API — zephyr-7b-beta      (same token, fallback model)
#   3. HuggingFace Inference API — flan-t5-large       (smaller, faster, free tier)
#   4. Hardcoded fallback replies  (always works, no token needed)
#
# How to get a FREE token (takes 2 minutes):
#   1. Go to https://huggingface.co — create a free account
#   2. Go to https://huggingface.co/settings/tokens
#   3. Click "New token" → name it anything → Role: Read → Generate
#   4. Copy the token (starts with hf_...)
#   5. Paste it in your .env file:  HF_API_TOKEN=hf_xxxxxxxxxxxxxxxx
#   6. Restart the app

import os
import time
import requests
from dotenv import load_dotenv

# Load .env file automatically so HF_API_TOKEN is always picked up
load_dotenv()

# -- Model endpoints (tried in order) --
# Mistral-7B: best quality replies, may be slow on free tier
# Zephyr-7B:  good quality, slightly faster
# Flan-T5:    small model, very fast, always available on free tier
HF_MODELS = [
    "mistralai/Mistral-7B-Instruct-v0.2",
    "HuggingFaceH4/zephyr-7b-beta",
    "google/flan-t5-large",
]

HF_API_BASE = "https://api-inference.huggingface.co/models/"
HF_TOKEN_ENV_KEY = "HF_API_TOKEN"

# -- Fallback replies (used only when ALL API attempts fail) --
FALLBACK_REPLIES = {
    "High": (
        "I appreciate that you have an opinion, but I would prefer to engage "
        "in respectful conversation. I am going to step away from this interaction."
    ),
    "Medium": (
        "Thank you for sharing your thoughts. I would appreciate if we could "
        "keep the conversation constructive and respectful."
    ),
    "Low": (
        "Thanks for your comment. Happy to discuss further if you would like."
    ),
}


def _get_token() -> str:
    """
    Read HF_API_TOKEN from environment or .env file.
    Returns empty string if not set.
    """
    return os.getenv(HF_TOKEN_ENV_KEY, "").strip()


def _build_prompt(comment: str, category: str, model_name: str) -> str:
    """
    Build the prompt. Format differs slightly per model family.

    Mistral and Zephyr use [INST] instruction tags.
    Flan-T5 uses a plain instruction prefix.
    """
    instruction = (
        "You are a calm and empathetic assistant. "
        "Write exactly ONE short reply (1-2 sentences) to the following comment. "
        "Be polite, non-toxic, and non-escalating. "
        "Output only the reply itself — no explanation, no prefix, no quotes."
    )

    context_map = {
        "High":   "This comment is highly toxic and harmful.",
        "Medium": "This comment is somewhat negative or passive-aggressive.",
        "Low":    "This comment is mildly negative but mostly harmless.",
    }
    context = context_map.get(category, "This is a potentially negative comment.")

    if "flan" in model_name.lower():
        # Flan-T5 works better with a simpler prefix format
        return (
            f"Task: Write a polite, non-toxic reply to this comment.\n"
            f"Context: {context}\n"
            f"Comment: {comment}\n"
            f"Reply:"
        )

    # Mistral-Instruct / Zephyr format
    return (
        f"<s>[INST] {instruction}\n\n"
        f"Context: {context}\n"
        f"Comment: \"{comment}\"\n\n"
        f"Reply: [/INST]"
    )


def _call_hf_api(model_name: str, prompt: str, token: str) -> str | None:
    """
    Call one HuggingFace Inference API model.

    Returns the reply string if successful, None if the call failed.

    Handles these common issues automatically:
    - 503 Model loading: waits and retries once (free tier cold start)
    - Timeout: returns None so next model is tried
    - Empty response: returns None
    """
    url = HF_API_BASE + model_name
    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 80,
            "temperature": 0.7,
            "do_sample": True,
            "return_full_text": False,
        },
        "options": {
            "wait_for_model": True,   # wait instead of getting 503 immediately
            "use_cache": False,       # generate a fresh reply each time
        }
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=20)

        # 503 means model is loading (cold start on free tier)
        # wait_for_model=True should handle this but some models ignore it
        if response.status_code == 503:
            print(f"  Model {model_name} is loading, waiting 15s...")
            time.sleep(15)
            response = requests.post(url, headers=headers, json=payload, timeout=25)

        # 401 = bad token, 404 = model not found — do not retry
        if response.status_code in (401, 404):
            print(f"  {model_name}: HTTP {response.status_code} — skipping")
            return None

        response.raise_for_status()
        result = response.json()

        # Parse response: [{"generated_text": "..."}]
        if isinstance(result, list) and len(result) > 0:
            text = result[0].get("generated_text", "").strip()

            # Clean up any prompt fragments that leaked into the output
            text = text.split("[/INST]")[-1].strip()
            text = text.split("Reply:")[-1].strip()
            text = text.strip('"\'')

            if len(text) > 10:   # ignore trivially short outputs
                return text

    except requests.exceptions.Timeout:
        print(f"  {model_name}: timed out")
    except requests.exceptions.RequestException as e:
        print(f"  {model_name}: request error — {e}")
    except Exception as e:
        print(f"  {model_name}: unexpected error — {e}")

    return None


def generate_safe_reply(comment: str, category: str = "Medium") -> str:
    """
    Generate a safe, polite reply for a toxic or negative comment.

    Tries HuggingFace API models in order, falls back to hardcoded
    replies if the token is missing or all API calls fail.

    Args:
        comment:  The original comment text.
        category: Impact category — 'Low', 'Medium', or 'High'.

    Returns:
        A clean reply string. Never raises an exception.
    """
    token = _get_token()

    if not token:
        # No token configured — tell the user exactly what to do
        print(
            "HF_API_TOKEN not set. Using fallback reply.\n"
            "To enable AI replies: add HF_API_TOKEN=hf_xxx to your .env file.\n"
            "Get a free token at: https://huggingface.co/settings/tokens"
        )
        return FALLBACK_REPLIES.get(category, FALLBACK_REPLIES["Medium"])

    # Try each model in order
    for model_name in HF_MODELS:
        print(f"  Trying model: {model_name}")
        prompt = _build_prompt(comment, category, model_name)
        reply = _call_hf_api(model_name, prompt, token)
        if reply:
            print(f"  Success with: {model_name}")
            return reply

    # All models failed — use fallback
    print("  All HF API attempts failed. Using fallback reply.")
    return FALLBACK_REPLIES.get(category, FALLBACK_REPLIES["Medium"])


def test_token() -> dict:
    """
    Test whether the current HF_API_TOKEN is valid.
    Call this to diagnose issues without running the full app.

    Usage:
        python -c "from src.pipeline.reply_generator import test_token; test_token()"

    Returns:
        dict with keys: token_set, token_valid, model_available, reply
    """
    result = {
        "token_set": False,
        "token_valid": False,
        "model_available": False,
        "reply": None,
        "error": None,
    }

    token = _get_token()
    if not token:
        result["error"] = "HF_API_TOKEN is not set in your .env file"
        print("FAIL  Token not set.")
        print("      Add HF_API_TOKEN=hf_xxx to your .env file")
        print("      Get a free token at: https://huggingface.co/settings/tokens")
        return result

    result["token_set"] = True
    print(f"OK    Token found: hf_...{token[-6:]}")

    # Test with the smallest model first for a quick check
    test_model = "google/flan-t5-large"
    test_prompt = _build_prompt("You are useless.", "High", test_model)
    reply = _call_hf_api(test_model, test_prompt, token)

    if reply:
        result["token_valid"] = True
        result["model_available"] = True
        result["reply"] = reply
        print(f"OK    Token is valid")
        print(f"OK    Model responded: {test_model}")
        print(f"OK    Sample reply: {reply}")
    else:
        result["error"] = "Token set but API call failed — model may be loading, try again in 30s"
        print("FAIL  API call failed.")
        print("      This often means the model is cold-starting on the free tier.")
        print("      Wait 30 seconds and run this again.")

    return result