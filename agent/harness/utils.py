"""Token helpers (tiktoken)."""

from __future__ import annotations

import os
from typing import Any
from pathlib import Path

import tiktoken

_cache_dir = Path(__file__).resolve().parent / ".tiktoken_cache"
_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(_cache_dir))

encoder = tiktoken.get_encoding("cl100k_base")


def num_tokens_from_string(string: str) -> int:
    """Returns the number of tokens in a text string."""
    try:
        return len(encoder.encode(string or ""))
    except Exception:
        return 0


def total_token_count_from_response(resp: Any) -> int:
    """Extract total tokens from an LLM response in various formats."""
    if resp is None:
        return 0

    try:
        if hasattr(resp, "usage") and hasattr(resp.usage, "total_tokens"):
            return int(resp.usage.total_tokens)
    except Exception:
        pass

    try:
        if hasattr(resp, "usage_metadata") and hasattr(
            resp.usage_metadata, "total_tokens"
        ):
            return int(resp.usage_metadata.total_tokens)
    except Exception:
        pass

    try:
        if (
            hasattr(resp, "meta")
            and hasattr(resp.meta, "billed_units")
            and hasattr(resp.meta.billed_units, "input_tokens")
        ):
            return int(resp.meta.billed_units.input_tokens)
    except Exception:
        pass

    if isinstance(resp, dict) and "usage" in resp and "total_tokens" in resp["usage"]:
        try:
            return int(resp["usage"]["total_tokens"])
        except Exception:
            pass

    if (
        isinstance(resp, dict)
        and "usage" in resp
        and "input_tokens" in resp["usage"]
        and "output_tokens" in resp["usage"]
    ):
        try:
            return int(resp["usage"]["input_tokens"]) + int(
                resp["usage"]["output_tokens"]
            )
        except Exception:
            pass

    if (
        isinstance(resp, dict)
        and "meta" in resp
        and "tokens" in resp["meta"]
        and "input_tokens" in resp["meta"]["tokens"]
        and "output_tokens" in resp["meta"]["tokens"]
    ):
        try:
            return int(resp["meta"]["tokens"]["input_tokens"]) + int(
                resp["meta"]["tokens"]["output_tokens"]
            )
        except Exception:
            pass
    return 0


def truncate(string: str, max_len: int) -> str:
    """Truncate text to at most max_len tokens."""
    if max_len <= 0:
        return ""
    return encoder.decode(encoder.encode(string or "")[:max_len])
