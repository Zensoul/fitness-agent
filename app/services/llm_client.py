import os
import httpx

LLM_API_URL = os.getenv("LLM_API_URL", "http://textgen:7860/api/generate")  # configurable

def call_local_llm(prompt: str, max_new_tokens: int = 256):
    payload = {"prompt": prompt, "max_new_tokens": max_new_tokens}
    # NOTE: adjust the POST path to match your LLM server's API.
    with httpx.Client(timeout=60) as client:
        r = client.post(LLM_API_URL, json=payload)
        r.raise_for_status()
        data = r.json()
        # adapt this depending on your server's response format
        return data.get("generated_text") or data.get("text") or str(data)
