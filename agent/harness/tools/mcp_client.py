"""MCP client via the official SDK — any Streamable HTTP endpoint by name or URL."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
from collections.abc import AsyncIterator, Coroutine, Mapping
from contextlib import asynccontextmanager
from typing import Any, TypeVar
from urllib.parse import urlparse

from mcp import ClientSession, types
from mcp.client.streamable_http import streamablehttp_client

from harness.hitl import ToolCategory, category_from_tool_descriptor
from harness.turn_scope import active_session_id, active_user_id

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _is_http_url(value: str) -> bool:
    try:
        parsed = urlparse(value)
    except Exception:  # noqa: BLE001
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine from sync harness code (tools / turn resume)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Already inside an event loop (e.g. LiveKit): run on a fresh thread.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _tool_as_dict(tool: types.Tool) -> dict[str, Any]:
    return tool.model_dump(by_alias=True, exclude_none=True)


def _result_as_text(result: types.CallToolResult) -> str:
    texts: list[str] = []
    for block in result.content or []:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text:
            texts.append(text)
    body = "\n".join(texts) if texts else result.model_dump_json(by_alias=True)
    if result.isError:
        return json.dumps({"ok": False, "error": body})
    return body


class McpClient:
    """Official MCP SDK client for Streamable HTTP servers.

    Resolve a registry name or pass a raw http(s) URL. No product servers baked in.
    """

    def __init__(
        self,
        *,
        servers: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        sse_read_timeout: float = 300.0,
        client_name: str = "supersupport-harness",
        client_version: str = "0.1.0",
    ) -> None:
        self._servers: dict[str, str] = {
            str(k).strip(): str(v).strip().rstrip("/")
            for k, v in dict(servers or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self._headers: dict[str, str] = {
            str(k): str(v) for k, v in dict(headers or {}).items() if k
        }
        key = (api_key or "").strip()
        if key and "Authorization" not in self._headers:
            self._headers["Authorization"] = f"Bearer {key}"
        self._timeout = timeout
        self._sse_read_timeout = sse_read_timeout
        self._client_info = types.Implementation(
            name=client_name,
            version=client_version,
        )
        # catalog keyed by resolved URL
        self._tool_catalog: dict[str, dict[str, dict[str, Any]]] = {}

    # --- registry -----------------------------------------------------------

    def register(self, name: str, url: str) -> None:
        key = (name or "").strip()
        endpoint = (url or "").strip().rstrip("/")
        if not key or not endpoint:
            raise ValueError("name and url are required")
        if not _is_http_url(endpoint):
            raise ValueError(f"url must be http(s), got {endpoint!r}")
        self._servers[key] = endpoint

    def unregister(self, name: str) -> None:
        self._servers.pop((name or "").strip(), None)

    def servers(self) -> dict[str, str]:
        return dict(self._servers)

    def list_server_names(self) -> list[str]:
        return sorted(self._servers.keys())

    def resolve(self, server: str) -> str:
        """Resolve a registry name or pass through an http(s) URL."""
        key = (server or "").strip()
        if not key:
            raise ValueError("server is required")
        if key in self._servers:
            return self._servers[key]
        if _is_http_url(key):
            return key.rstrip("/")
        known = ", ".join(self.list_server_names()) or "(none)"
        raise ValueError(
            f"Unknown MCP server {key!r}. Known names: {known}. "
            "Pass a registered name or an http(s) URL."
        )

    # --- session ------------------------------------------------------------

    @asynccontextmanager
    async def _session(self, url: str) -> AsyncIterator[ClientSession]:
        headers = dict(self._headers) or None

        def _httpx_client_factory(
            headers: dict[str, str] | None = None,
            timeout: Any = None,
            auth: Any = None,
        ):
            # TODO: why is this needed why not just no_proxu?
            # Ignore process HTTP(S)_PROXY — compose/host proxies break
            # in-container calls to 127.0.0.1 MCP endpoints.
            import httpx

            kwargs: dict[str, Any] = {
                "follow_redirects": True,
                "trust_env": False,
            }
            if timeout is None:
                kwargs["timeout"] = httpx.Timeout(30.0)
            else:
                kwargs["timeout"] = timeout
            if headers:
                kwargs["headers"] = headers
            if auth is not None:
                kwargs["auth"] = auth
            return httpx.AsyncClient(**kwargs)

        async with streamablehttp_client(
            url,
            headers=headers,
            timeout=self._timeout,
            sse_read_timeout=self._sse_read_timeout,
            httpx_client_factory=_httpx_client_factory,
        ) as (read, write, _get_session_id):
            async with ClientSession(
                read,
                write,
                client_info=self._client_info,
            ) as session:
                await session.initialize()
                yield session

    async def _list_tools_async(self, url: str) -> list[dict[str, Any]]:
        async with self._session(url) as session:
            listed = await session.list_tools()
            tools = [_tool_as_dict(t) for t in listed.tools]
            self._tool_catalog[url] = {
                str(t.get("name") or ""): t for t in tools if t.get("name")
            }
            return tools

    async def _call_tool_async(
        self,
        url: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        async with self._session(url) as session:
            result = await session.call_tool(tool_name, arguments=arguments)
            return _result_as_text(result)

    # --- public sync API ----------------------------------------------------

    @staticmethod
    def _inject_context(arguments: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in arguments.items() if v is not None}
        sid = active_session_id()
        uid = active_user_id()
        if sid and not out.get("session_id"):
            out["session_id"] = sid
        if uid and not out.get("user_id"):
            out["user_id"] = uid
        return out

    def list_tools(self, server: str) -> list[dict[str, Any]]:
        url = self.resolve(server)
        return _run_async(self._list_tools_async(url))

    def classify_tool(self, server: str, tool_name: str) -> ToolCategory:
        """Category for gating. Missing descriptor → UNKNOWN (unsafe / fail closed)."""
        desc = self._tool_descriptor(server, tool_name)
        if not desc:
            return ToolCategory.UNKNOWN
        return category_from_tool_descriptor(desc)

    def _tool_descriptor(self, server: str, tool_name: str) -> dict[str, Any] | None:
        """Lookup tool descriptor from MCP list_tools cache.

        Returns None when the tool (or its annotations/desc) is missing or the
        MCP catalog cannot be fetched — callers must treat that as unsafe
        (UNKNOWN), not as an error.
        """
        url = self.resolve(server)
        tool = (tool_name or "").strip()
        if not tool:
            return None
        catalog = self._tool_catalog.get(url)
        if catalog is None:
            try:
                self.list_tools(url)
            except Exception:  # noqa: BLE001
                logger.exception(
                    "MCP list_tools failed for tool descriptor server=%s", server
                )
                return None
            catalog = self._tool_catalog.get(url) or {}
        desc = catalog.get(tool)
        if desc:
            return desc
        try:
            self.list_tools(url)
        except Exception:  # noqa: BLE001
            return None
        return (self._tool_catalog.get(url) or {}).get(tool)

    def validate_tool_arguments(
        self,
        server: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> None:
        """Validate args against the tool inputSchema. Raise ValueError on failure."""
        from jsonschema import ValidationError, validate

        tool = (tool_name or "").strip()
        if not tool:
            raise ValueError("tool_name is required")
        desc = self._tool_descriptor(server, tool)
        if not desc:
            # Missing MCP desc/annotations → unsafe at classify time; skip schema check.
            return
        schema = desc.get("inputSchema")
        if schema is None:
            schema = desc.get("input_schema")
        if not schema:
            return
        try:
            validate(instance=dict(arguments or {}), schema=schema)
        except ValidationError as exc:
            raise ValueError(f"Invalid tool arguments: {exc.message}") from exc

    def call_tool(
        self,
        server: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> str:
        url = self.resolve(server)
        tool = (tool_name or "").strip()
        if not tool:
            raise ValueError("tool_name is required")
        args = self._inject_context(dict(arguments or {}))
        return _run_async(self._call_tool_async(url, tool, args))



def get_mcp_client() -> McpClient:
    """Build from the bound TurnScope (session servers + decrypted headers).

    Policy lives on ``TurnScope`` / ``current_turn_scope`` — no separate
    MCP ContextVar. Call sites must be inside ``bind_turn_scope``.
    """
    from harness.turn_scope import get_turn_scope

    scope = get_turn_scope()
    if scope is not None:
        return McpClient(
            servers=scope.mcp_servers,
            headers=scope.mcp_headers,
        )
    from harness.config import get_settings

    s = get_settings()
    return McpClient(
        servers=s.mcp_servers,
        headers=s.mcp_headers,
        api_key=s.harness_api_key,
    )
