"""Thin HTTP client for harness API."""

from __future__ import annotations

import json
from typing import Any

import httpx


class HarnessApi:
    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def health(self) -> httpx.Response:
        return self._client.get("/health")

    def create_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        r = self._client.post("/v1/sessions", json=payload)
        r.raise_for_status()
        return r.json()

    def get_session(self, session_id: str) -> dict[str, Any]:
        r = self._client.get(f"/v1/sessions/{session_id}")
        r.raise_for_status()
        return r.json()

    def get_state(self, session_id: str) -> dict[str, Any]:
        r = self._client.get(f"/v1/sessions/{session_id}/state")
        r.raise_for_status()
        return r.json()

    def turn(
        self,
        text: str,
        *,
        session_id: str,
        user_id: str = "",
        **extra: Any,
    ) -> dict[str, Any]:
        body = {
            "text": text,
            "session_id": session_id,
            "user_id": user_id or None,
            **extra,
        }
        r = self._client.post("/v1/turn", json=body)
        r.raise_for_status()
        return r.json()

    def turn_stream(
        self,
        text: str,
        *,
        session_id: str,
        user_id: str = "",
        **extra: Any,
    ) -> list[dict[str, Any]]:
        body = {
            "text": text,
            "session_id": session_id,
            "user_id": user_id or None,
            "speak": False,
            **extra,
        }
        with self._client.stream(
            "POST", "/v1/turn/stream", json=body, timeout=180.0
        ) as r:
            r.raise_for_status()
            events: list[dict[str, Any]] = []
            for line in r.iter_lines():
                if not line or not str(line).strip():
                    continue
                events.append(json.loads(line))
            return events

    def resume_stream(
        self,
        *,
        session_id: str,
        confirmation_id: str,
        decision: str = "approve",
        **extra: Any,
    ) -> list[dict[str, Any]]:
        body = {
            "session_id": session_id,
            "confirmation_id": confirmation_id,
            "decision": decision,
            "speak": False,
            **extra,
        }
        with self._client.stream(
            "POST", "/v1/turn/resume", json=body, timeout=180.0
        ) as r:
            r.raise_for_status()
            events: list[dict[str, Any]] = []
            for line in r.iter_lines():
                if not line or not str(line).strip():
                    continue
                events.append(json.loads(line))
            return events

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        session_id: str = "",
        user_id: str = "",
    ) -> dict[str, Any]:
        r = self._client.post(
            "/v1/tools/call",
            json={
                "name": name,
                "arguments": arguments or {},
                "session_id": session_id or None,
                "user_id": user_id or None,
            },
        )
        r.raise_for_status()
        return r.json()

    def get_memory(
        self, *, target: str, user_id: str, session_id: str = ""
    ) -> httpx.Response:
        params: dict[str, str] = {"target": target, "user_id": user_id}
        if session_id:
            params["session_id"] = session_id
        return self._client.get("/v1/memory", params=params)

    def put_memory(
        self,
        *,
        target: str,
        content: str,
        user_id: str | None,
        session_id: str = "",
    ) -> httpx.Response:
        body: dict[str, Any] = {
            "target": target,
            "content": content,
            "user_id": user_id,
        }
        if session_id:
            body["session_id"] = session_id
        return self._client.put("/v1/memory", json=body)

    def search_history(
        self,
        session_id: str,
        q: str,
        *,
        top_k: int = 5,
    ) -> dict[str, Any]:
        r = self._client.get(
            f"/v1/sessions/{session_id}/history/search",
            params={"q": q, "top_k": top_k},
        )
        r.raise_for_status()
        return r.json()

    def get_history(
        self,
        session_id: str,
        *,
        limit: int = 500,
        offset: int = 0,
        visible_only: bool = False,
    ) -> dict[str, Any]:
        r = self._client.get(
            f"/v1/sessions/{session_id}/history",
            params={
                "limit": limit,
                "offset": offset,
                "visible_only": visible_only,
            },
        )
        r.raise_for_status()
        return r.json()

    def close(self) -> None:
        self._client.close()
