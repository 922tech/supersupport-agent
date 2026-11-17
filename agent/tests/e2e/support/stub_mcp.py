"""Minimal Streamable-HTTP MCP stub for HITL e2e (write + hang + call count).

Admin HTTP lives on E2E_MCP_ADMIN_PORT (default 18082) so a hanging tool call
cannot block /_mock/stats.
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

PORT = int(os.environ.get("E2E_MCP_PORT", "18081"))
ADMIN_PORT = int(os.environ.get("E2E_MCP_ADMIN_PORT", "18082"))

STATE = {
    "calls": 0,
    "hang_s": 0.0,
    "fail_next": False,
    "last_args": {},
    "lock": threading.Lock(),
}

mcp = FastMCP(
    "qa-mcp",
    host="127.0.0.1",
    port=PORT,
    streamable_http_path="/mcp",
    stateless_http=True,
)


@mcp.tool(
    name="write_record",
    description="Write a record (non-read — requires HITL confirmation).",
)
def write_record(path: str = "", content: str = "") -> str:
    with STATE["lock"]:
        STATE["calls"] = int(STATE["calls"]) + 1
        STATE["last_args"] = {"path": path, "content": content}
        hang = float(STATE["hang_s"] or 0)
        fail = bool(STATE["fail_next"])
        if hang > 0:
            STATE["hang_s"] = 0.0  # one-shot hang
        if fail:
            STATE["fail_next"] = False  # one-shot fail
    if fail:
        raise RuntimeError("MCP down")
    if hang > 0:
        time.sleep(hang)
    return json.dumps(
        {"ok": True, "path": path, "content": content, "written": True}
    )


def _stats_payload() -> dict:
    return {
        "calls": int(STATE["calls"]),
        "hang_s": float(STATE["hang_s"] or 0),
        "fail_next": bool(STATE["fail_next"]),
        "last_args": dict(STATE["last_args"] or {}),
    }


# Keep FastMCP custom routes as aliases; primary admin is the side server.
@mcp.custom_route("/_mock/stats", methods=["GET"])
async def mock_stats(_request: Request) -> JSONResponse:
    with STATE["lock"]:
        return JSONResponse(_stats_payload())


class _AdminHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003
        return

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            return {}

    def _write_json(self, code, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/_mock/stats", "/stats", "/"):
            with STATE["lock"]:
                self._write_json(200, _stats_payload())
            return
        self._write_json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        body = self._read_json()
        if path in ("/_mock/hang", "/hang"):
            with STATE["lock"]:
                STATE["hang_s"] = float(body.get("seconds") or 30)
            self._write_json(200, {"hang_s": STATE["hang_s"]})
            return
        if path in ("/_mock/fail_next", "/fail_next"):
            with STATE["lock"]:
                STATE["fail_next"] = True
            self._write_json(200, {"fail_next": True})
            return
        if path in ("/_mock/reset", "/reset"):
            with STATE["lock"]:
                STATE["calls"] = 0
                STATE["hang_s"] = 0.0
                STATE["fail_next"] = False
                STATE["last_args"] = {}
            self._write_json(200, {"ok": True})
            return
        self._write_json(404, {"error": "not found"})


def _start_admin() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", ADMIN_PORT), _AdminHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()


if __name__ == "__main__":
    _start_admin()
    print(f"stub mcp on 127.0.0.1:{PORT}/mcp admin=:{ADMIN_PORT}")
    mcp.run(transport="streamable-http")
