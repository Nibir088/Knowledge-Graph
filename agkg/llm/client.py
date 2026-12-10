"""Thin Claude API wrapper used by the LLM components (optional: pip install anthropic).

Credentials: `ant auth login`, or set ANTHROPIC_API_KEY. Every call returns JSON validated by a schema
(structured outputs). Refusals are re-run on Anthropic's recommended fallback model (server-side fallbacks).
"""
from __future__ import annotations

import json
import os

MODEL = os.environ.get("AGKG_LLM_MODEL", "claude-opus-5-5")


class LLMUnavailable(RuntimeError):
    pass


_client = None


def client():
    global _client
    if _client is None:
        try:
            import anthropic
        except ImportError as e:
            raise LLMUnavailable("the LLM steps need the anthropic SDK: pip install anthropic, then "
                                 "`ant auth login` (or set ANTHROPIC_API_KEY)") from e
        _client = anthropic.Anthropic()
    return _client


def ask_json(system: str, prompt: str, schema: dict, effort: str = "medium", max_tokens: int = 16000) -> dict:
    """One request; returns the parsed JSON object (schema-valid)."""
    r = client().beta.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=system,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": prompt}],
    )
    if r.stop_reason == "refusal":
        raise LLMUnavailable(f"the model declined the request ({getattr(r.stop_details, 'category', None)})")
    if r.stop_reason == "max_tokens":
        raise LLMUnavailable("response cut off at max_tokens")
    text = next(b.text for b in r.content if b.type == "text")
    return json.loads(text)


def obj(props: dict, required=None) -> dict:
    """JSON-schema object helper (all properties required, no extras)."""
    return {"type": "object", "properties": props, "required": list(required or props), "additionalProperties": False}
