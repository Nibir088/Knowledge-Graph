"""LLM client for the optional LLM steps: a local open-weight model (Qwen) behind an OpenAI-compatible server.
No paid API, no extra package (plain HTTP with requests).

Start a server on a GPU node, for example with vLLM:
    vllm serve <Qwen model folder or HF id> --port 8000
or Ollama (`ollama serve`, then `ollama pull <qwen tag>`; URL http://localhost:11434/v1).

Settings (environment variables):
    AGKG_LLM_URL      server base URL                     default http://localhost:8000/v1
    AGKG_LLM_MODEL    model name as the server lists it   default: the first model the server serves
    AGKG_LLM_THINK    1 = let the model think first        default 0 (faster; JSON answers only)
    AGKG_LLM_TIMEOUT  seconds per request                 default 600

Every call asks for JSON matching a schema (the server's guided decoding when it supports it); the answer is
parsed, checked for the required keys and retried once if it does not parse.
"""
from __future__ import annotations

import json
import os
import re

import requests

URL = os.environ.get("AGKG_LLM_URL", "http://localhost:8000/v1").rstrip("/")
THINK = os.environ.get("AGKG_LLM_THINK", "0") == "1"
TIMEOUT = float(os.environ.get("AGKG_LLM_TIMEOUT", "600"))


class LLMUnavailable(RuntimeError):
    pass


_model = None


def model() -> str:
    global _model
    if _model is None:
        _model = os.environ.get("AGKG_LLM_MODEL")
        if not _model:
            try:
                r = requests.get(f"{URL}/models", timeout=30)
                r.raise_for_status()
                _model = r.json()["data"][0]["id"]
            except Exception as e:
                raise LLMUnavailable(f"no LLM server at {URL} ({e}). Start one (see agkg/llm/client.py) or set "
                                     "AGKG_LLM_URL / AGKG_LLM_MODEL") from e
    return _model


def _parse(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a < 0 or b <= a:
            raise
        return json.loads(text[a:b + 1])


def ask_json(system: str, prompt: str, schema: dict, effort: str = "medium", max_tokens: int = 8192) -> dict:
    """One request; returns the parsed JSON object. `effort` is kept for the call sites (unused locally)."""
    body = {
        "model": model(),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt + "\n\nAnswer with one JSON object matching this schema:\n"
                      + json.dumps(schema)}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
        "chat_template_kwargs": {"enable_thinking": THINK},
    }
    last = None
    for _ in range(2):
        try:
            r = requests.post(f"{URL}/chat/completions", json=body, timeout=TIMEOUT)
        except requests.RequestException as e:
            raise LLMUnavailable(f"LLM server at {URL} not reachable: {e}") from e
        if r.status_code >= 400:
            raise LLMUnavailable(f"LLM server error {r.status_code}: {r.text[:500]}")
        msg = r.json()["choices"][0]["message"]
        try:
            out = _parse(msg.get("content") or "")
            missing = [k for k in schema.get("required", []) if k not in out]
            if not missing:
                return out
            last = f"missing keys {missing}"
        except json.JSONDecodeError as e:
            last = f"not JSON: {e}"
    raise LLMUnavailable(f"the model did not return valid JSON twice ({last})")


def obj(props: dict, required=None) -> dict:
    """JSON-schema object helper (all properties required, no extras)."""
    return {"type": "object", "properties": props, "required": list(required or props), "additionalProperties": False}
