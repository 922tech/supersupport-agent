"""Minimal OpenAI-compatible mock for phase-1 soaks (chat + compress + HITL tools).

Start with ``python -m support.mock_openai``.
Point harness ``OPENROUTER_BASE_URL`` at ``http://127.0.0.1:<port>/v1``.
Start the harness with ``HTTP_PROXY=`` empty.

Markers in user text:
- ``[WRITE]`` → one ``call_mcp_tool`` (write_record) then final text after tool result
- ``[WRITE_CHAIN]`` → two write pauses (second after first tool result)

Admin:
- ``POST /_mock/mode`` ``{"mode":"ok"|"timeout"|"reject_json"}``
- ``GET /_mock/summarizer``
- ``GET /_mock/last_tool`` (last tool-role message content seen)
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse


COMPRESS_MARKERS = (
    "DATA to summarize",
    "context checkpoint",
    "TURNS TO SUMMARIZE",
    "[REDACTED]",
)
PRIOR_MARKER = "PREVIOUS SUMMARY:"
MCP_SERVER = "qa-mcp"
MCP_TOOL = "write_record"


@dataclass
class MockState:
    mode: str = "ok"  # ok | timeout | reject_json
    timeout_s: float = 12.0
    last_summarizer_body: str = ""
    last_summarizer_had_prior: bool = False
    summarizer_calls: int = 0
    chat_calls: int = 0
    last_tool_content: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock)

    def set_mode(self, mode: str) -> None:
        with self.lock:
            self.mode = mode

    def snapshot_summarizer(self) -> dict[str, Any]:
        with self.lock:
            return {
                "calls": self.summarizer_calls,
                "body": self.last_summarizer_body,
                "had_prior": self.last_summarizer_had_prior,
            }

    def snapshot_last_tool(self) -> dict[str, Any]:
        with self.lock:
            return {"content": self.last_tool_content}


STATE = MockState()


def _prior_nonempty(body: str) -> bool:
    if PRIOR_MARKER not in body:
        return False
    idx = body.find(PRIOR_MARKER)
    after = body[idx + len(PRIOR_MARKER) :]
    chunk = after[:200].replace("\\n", "\n")
    line = chunk.split("NEW TURNS", 1)[0].strip()
    return bool(line)


def _is_summarizer(payload: dict[str, Any]) -> bool:
    msgs = payload.get("messages") or []
    blob = json.dumps(msgs, ensure_ascii=False)
    low = blob.lower()
    return any(m.lower() in low for m in COMPRESS_MARKERS)


def _user_blob(msgs: list[Any]) -> str:
    parts: list[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").lower()
        if role in ("user", "human"):
            parts.append(str(m.get("content") or ""))
    return "\n".join(parts)


def _tool_message_count(msgs: list[Any]) -> int:
    n = 0
    for m in msgs:
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "tool":
            n += 1
    return n


def _write_tool_args(*, call_n: int) -> dict[str, Any]:
    inner = json.dumps(
        {"path": f"/qa/write-{call_n}", "content": f"payload-{call_n}"},
        ensure_ascii=False,
    )
    return {
        "server": MCP_SERVER,
        "tool_name": MCP_TOOL,
        "arguments_json": inner,
    }


def _decide(payload: dict[str, Any]) -> dict[str, Any]:
    """Return either {\"type\":\"text\",\"content\":...} or {\"type\":\"tool\",...}."""
    if _is_summarizer(payload):
        with STATE.lock:
            STATE.summarizer_calls += 1
            body = json.dumps(payload.get("messages") or [], ensure_ascii=False)
            STATE.last_summarizer_body = body
            STATE.last_summarizer_had_prior = _prior_nonempty(body)
            mode = STATE.mode
            if mode in ("timeout", "reject_json"):
                STATE.mode = "ok"
        if mode == "timeout":
            time.sleep(STATE.timeout_s)
            return {"type": "text", "content": "late summary"}
        if mode == "reject_json":
            return {
                "type": "text",
                "content": '{"schema":{"type":"object"},"x":"'
                + ("J" * 4000)
                + '"}',
            }
        return {
            "type": "text",
            "content": (
                "## Catalog\n"
                f"- artifact ref=e2e-{STATE.summarizer_calls}\n"
                "- open: soak task\n"
            ),
        }

    msgs = list(payload.get("messages") or [])
    for m in msgs:
        if isinstance(m, dict) and str(m.get("role") or "").lower() == "tool":
            with STATE.lock:
                STATE.last_tool_content = str(m.get("content") or "")
    user_blob = _user_blob(msgs)
    n_tools = _tool_message_count(msgs)
    wants_chain = "[WRITE_CHAIN]" in user_blob
    wants_write = wants_chain or "[WRITE]" in user_blob

    if wants_write and n_tools == 0:
        return {
            "type": "tool",
            "name": "call_mcp_tool",
            "call_id": "call_write_1",
            "arguments": _write_tool_args(call_n=1),
        }
    if wants_chain and n_tools == 1:
        return {
            "type": "tool",
            "name": "call_mcp_tool",
            "call_id": "call_write_2",
            "arguments": _write_tool_args(call_n=2),
        }

    with STATE.lock:
        STATE.chat_calls += 1
        n = STATE.chat_calls
    return {"type": "text", "content": f"ok turn {n}"}


def _mock_usage(*, prompt_tokens: int = 12, completion_tokens: int = 7) -> dict[str, Any]:
    """OpenRouter-ish usage payload (tokens + cost) for final-frame e2e checks."""
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost": 0.0015,
        "cost_details": {"total_cost": 0.0015},
    }


def _completion_json(content: str) -> dict[str, Any]:
    return {
        "id": "mock-chat",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": _mock_usage(),
    }


def _sse_text(content: str) -> bytes:
    lines: list[str] = []
    lines.append(
        "data: "
        + json.dumps(
            {
                "id": "mock-chat",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    }
                ],
            }
        )
    )
    lines.append(
        "data: "
        + json.dumps(
            {
                "id": "mock-chat",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": content},
                        "finish_reason": None,
                    }
                ],
            }
        )
    )
    lines.append(
        "data: "
        + json.dumps(
            {
                "id": "mock-chat",
                "object": "chat.completion.chunk",
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"}
                ],
            }
        )
    )
    # OpenAI include_usage-style trailing chunk (empty choices + usage).
    lines.append(
        "data: "
        + json.dumps(
            {
                "id": "mock-chat",
                "object": "chat.completion.chunk",
                "choices": [],
                "usage": _mock_usage(completion_tokens=max(1, len(content.split()))),
            }
        )
    )
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


def _sse_tool_call(name: str, call_id: str, arguments: dict[str, Any]) -> bytes:
    args_json = json.dumps(arguments, ensure_ascii=False)
    lines: list[str] = []
    lines.append(
        "data: "
        + json.dumps(
            {
                "id": "mock-chat",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": ""},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            }
        )
    )
    lines.append(
        "data: "
        + json.dumps(
            {
                "id": "mock-chat",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": args_json},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        )
    )
    lines.append(
        "data: "
        + json.dumps(
            {
                "id": "mock-chat",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        )
    )
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            return {}

    def _write_json(self, code: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _write_sse(self, payload: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/_mock/summarizer", "/v1/_mock/summarizer"):
            self._write_json(200, STATE.snapshot_summarizer())
            return
        if path in ("/_mock/last_tool", "/v1/_mock/last_tool"):
            self._write_json(200, STATE.snapshot_last_tool())
            return
        if path in ("/health", "/v1/models"):
            self._write_json(200, {"ok": True, "data": []})
            return
        self._write_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        payload = self._read_json()
        if path in ("/_mock/mode", "/v1/_mock/mode"):
            STATE.set_mode(str(payload.get("mode") or "ok"))
            self._write_json(200, {"mode": STATE.mode})
            return
        if path.endswith("/chat/completions"):
            decision = _decide(payload)
            if payload.get("stream"):
                if decision["type"] == "tool":
                    self._write_sse(
                        _sse_tool_call(
                            decision["name"],
                            decision["call_id"],
                            decision["arguments"],
                        )
                    )
                else:
                    self._write_sse(_sse_text(decision["content"]))
            else:
                if decision["type"] == "tool":
                    self._write_json(
                        200,
                        {
                            "id": "mock-chat",
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": decision["call_id"],
                                                "type": "function",
                                                "function": {
                                                    "name": decision["name"],
                                                    "arguments": json.dumps(
                                                        decision["arguments"]
                                                    ),
                                                },
                                            }
                                        ],
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                        },
                    )
                else:
                    self._write_json(200, _completion_json(decision["content"]))
            return
        self._write_json(404, {"error": "not found"})


def start_mock_server(
    host: str = "127.0.0.1", port: int = 18080
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


if __name__ == "__main__":
    import os

    port = int(os.environ.get("E2E_MOCK_PORT", "18080"))
    print(f"mock openai on 127.0.0.1:{port}")
    start_mock_server(port=port)
    threading.Event().wait()
