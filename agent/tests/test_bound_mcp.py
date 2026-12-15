"""Unit tests for bound MCP tools (normalize + StructuredTool wrap)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from api.main import BoundMcpTools
from harness.turn_scope import (
    make_turn_scope,
    normalize_bound_mcp_tools,
)
from harness.tools.bound_mcp import build_bound_mcp_tools


class TestNormalizeBoundMcpTools:
    def test_empty(self):
        assert normalize_bound_mcp_tools(None) == {}
        assert normalize_bound_mcp_tools({}) == {}

    def test_server_list(self):
        assert normalize_bound_mcp_tools({"ecom": ["run_kql", "run_kql", "x"]}) == {
            "ecom": ("run_kql", "x")
        }

    def test_rejects_all_and_star(self):
        with pytest.raises(ValueError):
            normalize_bound_mcp_tools("all")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            normalize_bound_mcp_tools({"*": ["t"]})
        with pytest.raises(ValueError):
            normalize_bound_mcp_tools({"ecom": "all"})
        with pytest.raises(ValueError):
            normalize_bound_mcp_tools({"ecom": ["all"]})


class TestBoundMcpToolsModel:
    def test_ok(self):
        m = BoundMcpTools.model_validate({"ecommerce": ["run_kql"]})
        assert m.root == {"ecommerce": ["run_kql"]}

    def test_rejects_all(self):
        with pytest.raises(ValidationError):
            BoundMcpTools.model_validate({"ecommerce": "all"})


class TestAllowsBoundTools:
    def test_bound_bypasses_empty_allowlist(self):
        scope = make_turn_scope(
            mcp_tools={},
            bound_mcp_tools={"ecommerce": ["run_kql"]},
        )
        assert scope.allows_mcp_tool("ecommerce", "run_kql")
        assert not scope.allows_mcp_tool("ecommerce", "other")


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []

    def list_tools(self, server: str):
        assert server == "ecommerce"
        return [
            {
                "name": "run_kql",
                "description": "Run a KQL query",
                "inputSchema": {
                    "type": "object",
                    "properties": {"hard_kql": {"type": "string"}},
                    "required": ["hard_kql"],
                },
            }
        ]

    def list_server_names(self):
        return ["ecommerce"]

    def validate_tool_arguments(self, server, tool_name, arguments=None):
        return None

    def classify_tool(self, server, tool_name):
        from harness.hitl import ToolCategory

        return ToolCategory.READ

    def call_tool(self, server, tool_name, arguments=None):
        self.calls.append((server, tool_name, dict(arguments or {})))
        return json.dumps({"ok": True, "rows": []})


class TestBuildBoundMcpTools:
    def test_builds_and_invokes(self):
        client = _FakeClient()
        tools = build_bound_mcp_tools(
            {"ecommerce": ["run_kql"]},
            client=client,
        )
        assert len(tools) == 1
        assert tools[0].name == "run_kql"
        scope = make_turn_scope(
            approval_mode="auto",
            mcp_tools="all",
            bound_mcp_tools={"ecommerce": ["run_kql"]},
            mcp_servers={"ecommerce": "http://127.0.0.1:9/mcp"},
        )
        from harness.turn_scope import bind_turn_scope
        from unittest.mock import patch

        with bind_turn_scope(scope):
            with patch(
                "harness.tools.mcp_client.get_mcp_client",
                return_value=client,
            ):
                # execute path uses get_mcp_client inside _execute_bound_mcp
                out = tools[0].invoke({"hard_kql": "status:active"})
        assert json.loads(out)["ok"] is True
        assert client.calls == [
            ("ecommerce", "run_kql", {"hard_kql": "status:active"})
        ]

    def test_missing_tool_raises(self):
        with pytest.raises(ValueError, match="not found"):
            build_bound_mcp_tools(
                {"ecommerce": ["nope"]},
                client=_FakeClient(),
            )


class TestSessionBoundMcpTools:
    def test_session_config_roundtrip(self):
        from tests.fakes import InMemorySessionConfigRepository

        repo = InMemorySessionConfigRepository()
        cfg = repo.create(
            session_id="s-bound",
            system_prompt="You are a test.",
            bound_mcp_tools={"ecommerce": ["run_kql"]},
        )
        assert cfg.bound_mcp_tools == {"ecommerce": ["run_kql"]}
        again = repo.get("s-bound")
        assert again is not None
        assert again.bound_mcp_tools == {"ecommerce": ["run_kql"]}
