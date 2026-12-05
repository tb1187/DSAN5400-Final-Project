"""LLM access with an on-disk cache.

Every LLM call in the project should go through cached_call(), so reruns are free and
results are reproducible. Cache key = (model, prompt template hash, filled prompt hash).
Changing a prompt template automatically produces new cache entries; old ones are kept.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

from . import DATA_DIR

CACHE_DIR = DATA_DIR / "cache" / "llm"


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_prompt(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def fill(template: str, **kwargs: str) -> str:
    # str.replace rather than str.format so braces in passages/JSON examples are safe
    out = template
    for k, v in kwargs.items():
        out = out.replace("{" + k + "}", v)
    return out


DEFAULT_MODEL = "claude-opus-5-5"


def anthropic_text(prompt: str, model: str, *, max_tokens: int = 16000,
                   output_config: dict | None = None) -> str:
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
        raise RuntimeError(f"{model} declined the request (category: {category}); request id {response._request_id}")
    if response.stop_reason == "max_tokens":
        raise RuntimeError(f"response hit max_tokens={max_tokens}; raise it or use smaller batches")
    if response.model != model:
        raise RuntimeError(f"asked for {model} but {response.model} answered")
    return "".join(block.text for block in response.content if block.type == "text")


def _call_model(prompt: str, model: str, temperature: float) -> str:
    """Default `call` for cached_call(): a plain-text Anthropic request.

    `temperature` is part of the cache key for older configs but isn't sent: current Claude
    models reject sampling parameters (control depth with output_config.effort instead).
    """
    return anthropic_text(prompt, model)


def cached_call(
    template: str,
    *,
    task: str,
    model: str | None = None,
    temperature: float = 0.0,
    call: Callable[[str, str, float], str] = _call_model,
    **fields: str,
) -> str:
    """Fill `template` with `fields`, call the model, and cache the raw response.

    `task` names the cache file (e.g. "theme_statements", "cluster_label").
    """
    model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    prompt = fill(template, **fields)
    key = f"{model}|{prompt_hash(template)}|{prompt_hash(prompt)}|t={temperature}"

    path = CACHE_DIR / f"{task}.jsonl"
    cache = _read_cache(path)
    if key in cache:
        return cache[key]

    response = call(prompt, model, temperature)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "model": model, "response": response}) + "\n")
    _CACHE_MEMO.setdefault(path, {})[key] = response
    return response


_CACHE_MEMO: dict[Path, dict[str, str]] = {}


def _read_cache(path: Path) -> dict[str, str]:
    if path not in _CACHE_MEMO:
        entries: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    entries[rec["key"]] = rec["response"]
        _CACHE_MEMO[path] = entries
    return _CACHE_MEMO[path]
