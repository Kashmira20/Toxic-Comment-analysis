# src/pipeline/reply_generator.py
# Generates a safe, constructive reply to a potentially toxic comment.
#
# Strategy (tries each in order until one works):
#   1. HuggingFace Inference API — Mistral-7B-Instruct
#   2. HuggingFace Inference API — zephyr-7b-beta
#   3. HuggingFace Inference API — flan-t5-large
#   4. Hardcoded fallback replies (always works, no token needed)

import os
import time
import requests
from dotenv import load_dotenv

from src.config import HF_API_BASE, HF_TOKEN_ENV_KEY, HF_MODELS

load_dotenv()

FALLBACK_REPLIES = {
    "High": (
        "I appreciate that you have an opinion, but I would prefer to engage "
        "in respectful conversation. I am going to step away from this interaction."
    ),
    "Medium": (
        "Thank you for sharing your thoughts. I would appreciate if we could "
        "keep the conversation constructive and respectful."
    ),
    "Low": ("Thanks for your comment. Happy to discuss further if you would like."),
}


def _get_token():
    """Read HF_API_TOKEN from environment. Returns empty string if not set."""
    return os.getenv(HF_TOKEN_ENV_KEY, "").strip()


def _build_prompt(comment, category, model_name):
    """Build the instruction prompt. Format differs by model family."""
    instruction = (
        "You are a calm and empathetic assistant. "
        "Write exactly ONE short reply (1-2 sentences) to the following comment. "
        "Be polite, non-toxic, and non-escalating. "
        "Output only the reply itself — no explanation, no prefix, no quotes."
    )
    context_map = {
        "High": "This comment is highly toxic and harmful.",
        "Medium": "This comment is somewhat negative or passive-aggressive.",
        "Low": "This comment is mildly negative but mostly harmless.",
    }
    context = context_map.get(category, "This is a potentially negative comment.")

    if "flan" in model_name.lower():
        return (
            "Task: Write a polite, non-toxic reply to this comment.\n"
            f"Context: {context}\n"
            f"Comment: {comment}\n"
            "Reply:"
        )

    return (
        f"<s>[INST] {instruction}\n\n"
        f"Context: {context}\n"
        f"Comment: \"{comment}\"\n\n"
        "Reply: [/INST]"
    )


def _call_hf_api(model_name, prompt, token):
    """
    Call one HuggingFace Inference API model.
    Returns the reply string if successful, None otherwise.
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
            "wait_for_model": True,
            "use_cache": False,
        },
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=20)

        if response.status_code == 503:
            print(f"  Model {model_name} is loading, waiting 15s...")
            time.sleep(15)
            response = requests.post(url, headers=headers, json=payload, timeout=25)

        if response.status_code in (401, 404):
            print(f"  {model_name}: HTTP {response.status_code} — skipping")
            return None

        response.raise_for_status()
        result = response.json()

        if isinstance(result, list) and len(result) > 0:
            text = result[0].get("generated_text", "").strip()
            text = text.split("[/INST]")[-1].strip()
            text = text.split("Reply:")[-1].strip()
            text = text.strip("\"'")
            if len(text) > 10:
                return text

    except requests.exceptions.Timeout:
        print(f"  {model_name}: timed out")
    except requests.exceptions.RequestException as e:
        print(f"  {model_name}: request error — {e}")
    except Exception as e:
        print(f"  {model_name}: unexpected error — {e}")

    return None


def generate_safe_reply(comment, category="Medium"):
    """
    Generate a safe, polite reply for a toxic or negative comment.
    Falls back to hardcoded replies if token missing or all API calls fail.
    """
    token = _get_token()

    if not token:
        print(
            "HF_API_TOKEN not set. Using fallback reply.\n"
            "Add HF_API_TOKEN=hf_xxx to your .env file.\n"
            "Get a free token at: https://huggingface.co/settings/tokens"
        )
        return FALLBACK_REPLIES.get(category, FALLBACK_REPLIES["Medium"])

    for model_name in HF_MODELS:
        print(f"  Trying model: {model_name}")
        prompt = _build_prompt(comment, category, model_name)
        reply = _call_hf_api(model_name, prompt, token)
        if reply:
            print(f"  Success with: {model_name}")
            return reply

    print("  All HF API attempts failed. Using fallback reply.")
    return FALLBACK_REPLIES.get(category, FALLBACK_REPLIES["Medium"])


def test_token():
    """
    Test whether the current HF_API_TOKEN is valid.
    Run from project root:
        python -c "from src.pipeline.reply_generator import test_token; test_token()"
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
        print("      Get a free token at: https://huggingface.co/settings/tokens")
        return result

    result["token_set"] = True
    print(f"OK    Token found: hf_...{token[-6:]}")

    test_model = "google/flan-t5-large"
    test_prompt = _build_prompt("You are useless.", "High", test_model)
    reply = _call_hf_api(test_model, test_prompt, token)

    if reply:
        result["token_valid"] = True
        result["model_available"] = True
        result["reply"] = reply
        print("OK    Token is valid")
        print(f"OK    Model responded: {test_model}")
        print(f"OK    Sample reply: {reply}")
    else:
        result["error"] = "Token set but API call failed — model may be cold-starting"
        print("FAIL  API call failed. Wait 30s and try again.")

    return result
