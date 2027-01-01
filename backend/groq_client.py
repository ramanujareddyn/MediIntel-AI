"""Lightweight Groq client wrapper with safe fallbacks.

The app reads `GROQ_API_KEY` and `GROQ_MODEL` from the local `.env`
file. If the key is missing or the API request fails, the wrapper
returns an empty response so the caller can use a clean local summary
without exposing a fallback disclaimer to the user.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import requests

model = None


def _load_local_env() -> None:
    """Load a local .env file without requiring python-dotenv."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return

    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            if not key or key in os.environ:
                continue

            os.environ[key] = value.strip().strip('"').strip("'")
    except Exception:
        # Failing to load the local .env should never break the app.
        pass


class _GroqRestModel:
    def __init__(self, api_key: str, model_name: str):
        self._api_key = api_key
        self._model_name = model_name
        self._endpoint = "https://api.groq.com/openai/v1/chat/completions"

    def generate_content(self, prompt: str) -> Any:
        try:
            response = requests.post(
                self._endpoint,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self._model_name,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    "temperature": 0.2,
                },
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
        except Exception:
            content = ""

        return SimpleNamespace(text=content)


_load_local_env()

API_KEY = os.environ.get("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")
MODEL_NAME = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

if API_KEY:
    model = _GroqRestModel(API_KEY, MODEL_NAME)
