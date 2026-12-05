
from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path

import requests


# --------------------------------------------------
# IMAGE HANDLING
# --------------------------------------------------

def _image_data_url(path: str | Path):
    raw = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


# --------------------------------------------------
# OPENAI EVALUATION (PRESERVED)
# --------------------------------------------------

def ask_openai(image_path, question, model="gpt-4.1-mini"):
    key = os.getenv("OPENAI_API_KEY")

    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    data_url = _image_data_url(image_path)

    payload = {
        "model": model,
        "input": [{
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": question + " Reply with only the answer, no explanation."
                },
                {
                    "type": "input_image",
                    "image_url": data_url
                }
            ]
        }]
    }

    response = requests.post(
        "https://api.openai.com/v1/responses",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=90
    )

    response.raise_for_status()
    body = response.json()

    texts = []

    for item in body.get("output", []):
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                texts.append(content.get("text", ""))

    return "\n".join(texts).strip()


# --------------------------------------------------
# GEMINI EVALUATION WITH RETRIES
# --------------------------------------------------

def ask_gemini(
    image_path,
    question,
    model="gemini-3.5-flash-lite",
    max_retries=5
):
    key = os.getenv("GEMINI_API_KEY")

    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    raw = Path(image_path).read_bytes()

    payload = {
        "contents": [{
            "parts": [
                {
                    "text": question
                    + " Reply with only the answer, no explanation."
                },
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": base64.b64encode(raw).decode("ascii")
                    }
                }
            ]
        }]
    }

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{model}:generateContent"
    )

    headers = {
        "x-goog-api-key": key,
        "Content-Type": "application/json"
    }

    retryable_statuses = {408, 429, 500, 502, 503, 504}

    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=90
            )

            if response.status_code in retryable_statuses:
                if attempt == max_retries:
                    raise RuntimeError(
                        f"Gemini temporary API error: "
                        f"HTTP {response.status_code}. "
                        "Maximum retry attempts reached."
                    )

                retry_after = response.headers.get("Retry-After")

                try:
                    wait_time = float(retry_after)
                except (TypeError, ValueError):
                    wait_time = min(2 ** attempt, 60)

                time.sleep(max(1, min(wait_time, 120)))
                continue

            if not response.ok:
                raise RuntimeError(
                    f"Gemini API error: HTTP {response.status_code}. "
                    f"{response.text[:500]}"
                )

            data = response.json()

            candidates = data.get("candidates", [])

            if not candidates:
                raise RuntimeError(
                    "Gemini returned no answer. Check the API response."
                )

            parts = candidates[0].get("content", {}).get("parts", [])

            answer = " ".join(
                part.get("text", "")
                for part in parts
                if part.get("text")
            ).strip()

            if not answer:
                raise RuntimeError("Gemini returned an empty answer.")

            return answer

        except requests.exceptions.Timeout:
            if attempt == max_retries:
                raise RuntimeError(
                    "Gemini request timed out after multiple attempts."
                )

            time.sleep(min(2 ** attempt, 60))

        except requests.exceptions.ConnectionError:
            if attempt == max_retries:
                raise RuntimeError(
                    "Could not connect to Gemini after multiple attempts."
                )

            time.sleep(min(2 ** attempt, 60))

    raise RuntimeError("Gemini evaluation failed.")


# --------------------------------------------------
# ANSWER NORMALIZATION
# --------------------------------------------------

def normalize(text):
    text = (text or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


# --------------------------------------------------
# ANSWER COMPARISON
# --------------------------------------------------

def evaluate_answer(prediction, reference):
    """
    Transparent exact-match evaluation after normalization.
    Differences in capitalization, punctuation and extra
    whitespace do not affect the comparison.
    """

    return normalize(prediction) == normalize(reference)
