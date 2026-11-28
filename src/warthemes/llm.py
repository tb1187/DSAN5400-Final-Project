"""LLM access with an on-disk cache.

Every LLM call in the project should go through cached_call(), so reruns are free and
results are reproducible. Cache key = (model, prompt template hash, filled prompt hash).
Changing a prompt template automatically produces new cache entries; old ones are kept.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable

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


def _call_model(prompt: str, model: str, temperature: float) -> str:
    """TODO(owner): call your chosen LLM API and return the response text.
    Read the key from the LLM_API_KEY environment variable (.env), never hard-code it."""
    raise NotImplementedError("Wire up the LLM client in warthemes/llm.py::_call_model")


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
    model = model or os.environ.get("LLM_MODEL", "unset-model")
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
