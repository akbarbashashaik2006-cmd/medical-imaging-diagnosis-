"""Minimal client for a local Ollama LLM (offline). Every caller has a deterministic fallback."""
from __future__ import annotations

import json
import re

import requests

from src import config as C


def status() -> dict:
    try:
        r = requests.get(f"{C.OLLAMA_URL}/api/tags", timeout=2)
        models = [m["name"] for m in r.json().get("models", [])]
        return {"running": True, "models": models, "model_available": any(m.startswith(C.LLM_MODEL) for m in models)}
    except Exception:
        return {"running": False, "models": [], "model_available": False}


def available() -> bool:
    return status()["model_available"]


def chat_json(system: str, user: str, temperature: float = 0.1) -> dict:
    """Ask the LLM for a JSON object. Raises on failure so callers can fall back."""
    r = requests.post(f"{C.OLLAMA_URL}/api/chat", timeout=C.LLM_TIMEOUT, json={
        "model": C.LLM_MODEL, "stream": False, "format": "json",
        "options": {"temperature": temperature, "num_ctx": 8192},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    })
    r.raise_for_status()
    text = r.json()["message"]["content"]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))
