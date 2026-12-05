"""Prompt helpers and one Anthropic Messages API call."""

from __future__ import annotations

import hashlib
from pathlib import Path


def prompt_hash(text: str) -> str:
    """Return a short SHA-256 hash of `text`, to identify a prompt or codebook version."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_prompt(path: Path) -> str:
    """Read a prompt template file."""
    return Path(path).read_text(encoding="utf-8")


def fill(template: str, **kwargs: str) -> str:
    # str.replace rather than str.format so braces in passages/JSON examples are safe
    """Replace each {key} in `template` with its value from `kwargs`."""
    out = template
    for k, v in kwargs.items():
        out = out.replace("{" + k + "}", v)
    return out


DEFAULT_MODEL = "claude-opus-5-5"


def anthropic_text(
    prompt: str, model: str, *, max_tokens: int = 16000, output_config: dict | None = None
) -> str:
    """One Messages API call; returns the response text.

    Credentials come from the environment (ANTHROPIC_API_KEY, or an `ant auth login`
    profile); never hard-code a key. There is deliberately no refusal fallback to another
    model: every label in a run must come from the same model, so a refusal or a truncated
    response is an error to look at, not something to paper over.
    """
    import anthropic  # imported here so the rest of the package works without the SDK

    client = anthropic.Anthropic()
    kwargs = {"output_config": output_config} if output_config else {}
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        **kwargs,
    )
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None) if response.stop_details else None
        raise RuntimeError(
            f"{model} declined the request (category: {category}); request id {response._request_id}"
        )
    if response.stop_reason == "max_tokens":
        raise RuntimeError(f"response hit max_tokens={max_tokens}; raise it or use smaller batches")
    if response.model != model:
        raise RuntimeError(f"asked for {model} but {response.model} answered")
    return "".join(block.text for block in response.content if block.type == "text")
