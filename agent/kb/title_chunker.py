"""TitleChunker — Go TitleChunker via subprocess (string → chunks)."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

_AGENT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_BIN = _AGENT_ROOT / "bin" / "title_chunker"
_DEFAULT_TIKTOKEN = _AGENT_ROOT / "harness" / ".tiktoken_cache"

_DEFAULT_LEVELS = [["^#[^#]", "^##[^#]", "^###[^#]", "^####[^#]"]]


class TitleChunkerMethod(StrEnum):
    GROUP = "group"
    HIERARCHY = "hierarchy"


class TitleChunkerOutputFormat(StrEnum):
    JSON = "json"
    MARKDOWN = "markdown"
    TEXT = "text"
    HTML = "html"
    CHUNKS = "chunks"


TitleChunkerHierarchy = Literal[1, 2, 3, 4, 5]


def _resolve_bin() -> Path:
    raw = (os.environ.get("TITLE_CHUNKER_BIN") or "").strip()
    if raw:
        return Path(raw)
    return _DEFAULT_BIN


def _tiktoken_dir() -> str:
    raw = (os.environ.get("TIKTOKEN_CACHE_DIR") or "").strip()
    if raw:
        return raw
    _DEFAULT_TIKTOKEN.mkdir(parents=True, exist_ok=True)
    return str(_DEFAULT_TIKTOKEN)


def title_chunker(
    *,
    text: str = "",
    name: str = "doc.md",
    method: TitleChunkerMethod = TitleChunkerMethod.GROUP,
    hierarchy: TitleChunkerHierarchy | None = 3,
    include_heading_content: bool = False,
    chunk_token_cap: int | None = None,
    min_chunk_tokens: int | None = None,
    min_chunk_length: int | None = None,
    levels: list[Any] | None = None,
    output_format: TitleChunkerOutputFormat = TitleChunkerOutputFormat.TEXT,
    timeout_seconds: float | None = None,
    **_ignored: Any,
) -> dict[str, Any]:
    """Split markdown/text into title-based chunks via the Go TitleChunker binary."""
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")

    try:
        method = TitleChunkerMethod(method)
    except ValueError as e:
        raise ValueError(
            f"method must be one of {[m.value for m in TitleChunkerMethod]}, got {method!r}"
        ) from e
    try:
        output_format = TitleChunkerOutputFormat(output_format)
    except ValueError as e:
        raise ValueError(
            f"output_format must be one of {[f.value for f in TitleChunkerOutputFormat]}, "
            f"got {output_format!r}"
        ) from e
    if hierarchy is not None:
        h = int(hierarchy)
        if h not in (1, 2, 3, 4, 5):
            raise ValueError(f"hierarchy must be 1..5 or None, got {hierarchy!r}")
        hierarchy = h  # type: ignore[assignment]

    bin_path = _resolve_bin()
    if not bin_path.is_file():
        raise FileNotFoundError(
            f"TitleChunker binary not found at {bin_path}. "
            "Place the binary at agent/bin/title_chunker or set TITLE_CHUNKER_BIN."
        )

    payload: dict[str, Any] = {
        "text": text,
        "name": name or "doc.md",
        "method": str(method),
        "include_heading_content": bool(include_heading_content),
        "output_format": str(output_format),
        "levels": levels if levels is not None else _DEFAULT_LEVELS,
    }
    if hierarchy is not None:
        payload["hierarchy"] = hierarchy
    if chunk_token_cap is not None:
        payload["chunk_token_cap"] = chunk_token_cap
    floor = min_chunk_tokens if min_chunk_tokens is not None else min_chunk_length
    if floor is not None:
        payload["min_chunk_tokens"] = floor

    timeout = timeout_seconds
    if timeout is None:
        raw_t = (os.environ.get("TITLE_CHUNKER_TIMEOUT_SECONDS") or "").strip()
        timeout = float(raw_t) if raw_t else 120.0

    env = os.environ.copy()
    env["TIKTOKEN_CACHE_DIR"] = _tiktoken_dir()
    env.setdefault("CGO_ENABLED", "0")

    logger.info(
        "title_chunker bin=%s method=%s name=%s text_len=%s",
        bin_path,
        payload["method"],
        payload["name"],
        len(text),
    )
    try:
        proc = subprocess.run(
            [str(bin_path)],
            input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            capture_output=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"TitleChunker timed out after {timeout}s") from exc

    if proc.returncode != 0:
        err_body = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        try:
            err_obj = json.loads(err_body) if err_body else {}
        except json.JSONDecodeError:
            err_obj = {}
        msg = err_obj.get("error") if isinstance(err_obj, dict) else None
        raise RuntimeError(
            msg or err_body or f"TitleChunker exited {proc.returncode}"
        )

    out_raw = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
    if not out_raw:
        raise RuntimeError("TitleChunker returned empty stdout")
    try:
        out = json.loads(out_raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"TitleChunker stdout is not JSON: {out_raw[:200]}") from exc
    if not isinstance(out, dict):
        raise RuntimeError(f"TitleChunker stdout must be an object, got {type(out)}")
    chunks = out.get("chunks")
    if chunks is None:
        chunks = []
    if not isinstance(chunks, list):
        raise RuntimeError(f"chunks must be a list, got {type(chunks).__name__}")
    return {"chunks": chunks}
