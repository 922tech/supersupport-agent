"""Unit tests: MCP normalize, cipher, TurnScope, checkpoint secret strip, client."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.main import McpServers, McpTools
from harness.cipher import X25519SealedBoxCipher, encrypt_mcp_credentials
from harness.enums import MCP_TOOLS_ALL
from harness.tools.mcp_client import get_mcp_client
from harness.session import normalize_mcp_servers
from harness.state import checkpoint_doc
from harness.cipher import mcp_headers_from_sealed
from harness.turn_scope import (
    bind_turn_scope,
    make_turn_scope,
    normalize_mcp_tools,
)


class TestNormalizeMcpTools:
    def test_all_and_none(self):
        assert normalize_mcp_tools(None) == {"*": (MCP_TOOLS_ALL,)}
        assert normalize_mcp_tools("all") == {"*": (MCP_TOOLS_ALL,)}
        assert normalize_mcp_tools({}) == {}

    def test_server_shapes(self):
        assert normalize_mcp_tools({"a": "all"}) == {"a": (MCP_TOOLS_ALL,)}
        assert normalize_mcp_tools({"a": ["t1", "t1", "t2"]}) == {"a": ("t1", "t2")}
        # already-normalized internal form
        assert normalize_mcp_tools({"*": (MCP_TOOLS_ALL,)}) == {"*": (MCP_TOOLS_ALL,)}

    def test_rejects_bad_shapes(self):
        with pytest.raises(ValueError):
            normalize_mcp_tools(["t1"])
        with pytest.raises(ValueError):
            normalize_mcp_tools({"a": ["all", "t1"]})
        with pytest.raises(ValueError):
            normalize_mcp_tools({"*": ["book"]})
        with pytest.raises(ValueError):
            normalize_mcp_tools("sometimes")


class TestNormalizeMcpServers:
    def test_urls(self):
        out = normalize_mcp_servers(
            {"intro-calls": "https://mcp.example/intro/mcp/"}
        )
        assert out == {"intro-calls": "https://mcp.example/intro/mcp"}

    def test_rejects_non_http(self):
        with pytest.raises(ValueError):
            normalize_mcp_servers({"a": "ftp://x"})


class TestMcpPydanticModels:
    def test_servers_model(self):
        m = McpServers.model_validate(
            {"intro-calls": "http://127.0.0.1:9/mcp"}
        )
        assert m.root["intro-calls"].endswith("/mcp")
        with pytest.raises(ValidationError):
            McpServers.model_validate({"a": "not-a-url"})

    def test_tools_model(self):
        assert McpTools.model_validate("all").root == "all"
        assert McpTools.model_validate({"s": ["t"]}).root == {"s": ["t"]}
        with pytest.raises(ValidationError):
            McpTools.model_validate(["bare-list"])


class TestCipherAndHeaders:
    def test_roundtrip(self, mcp_keypair):
        alias, _keys = mcp_keypair
        headers = {"Authorization": "Bearer abc", "X-Tenant": "t1"}
        sealed = encrypt_mcp_credentials(alias, headers)
        assert mcp_headers_from_sealed(alias, sealed) == headers
        assert mcp_headers_from_sealed(None, None) == {}
        with pytest.raises(ValueError):
            mcp_headers_from_sealed(alias, None)


class TestTurnScopeAndClient:
    def test_allows_and_client_from_scope(self):
        scope = make_turn_scope(
            session_id="s1",
            user_id="u1",
            mcp_tools={"intro-calls": ["book_slot"]},
            mcp_servers={"intro-calls": "http://127.0.0.1:9/mcp"},
            mcp_headers={"Authorization": "Bearer t"},
        )
        assert scope.allows_mcp_tool("intro-calls", "book_slot")
        assert not scope.allows_mcp_tool("intro-calls", "other")
        with bind_turn_scope(scope):
            client = get_mcp_client()
            assert client.resolve("intro-calls").endswith("/mcp")
            assert dict(client._headers) == {"Authorization": "Bearer t"}  # noqa: SLF001


class TestCheckpointNoSecrets:
    def test_strips_secrets_keeps_tools_and_auth_flag(self):
        doc = checkpoint_doc(
            {
                "session_id": "s1",
                "mcp_tools": {"intro-calls": ["book_slot"]},
                "mcp_auth": True,
                "mcp_headers": {"Authorization": "secret"},
                "mcp_credentials": "sealed",
                "mcp_key_alias": "voice-1",
                "pending": {"tool_name": "book_slot"},
            }
        )
        assert doc["mcp_tools"] == {"intro-calls": ["book_slot"]}
        assert doc["mcp_auth"] is True
        for k in (
            "mcp_headers",
            "mcp_credentials",
            "mcp_key_alias",
            "headers",
            "credentials",
        ):
            assert k not in doc


class TestMcpCatalogErrorDetail:
    def test_list_mcp_tools_flattens_exception_group(self, monkeypatch):
        import json
        from harness.tools import catalog

        class _Boom(Exception):
            def __init__(self):
                super().__init__("outer")
                self.exceptions = (ValueError("a"), RuntimeError("b"))

        class _Client:
            def list_server_names(self):
                return ["s"]

            def list_tools(self, name):
                raise _Boom()

        import harness.tools.mcp_client as mcp_mod

        monkeypatch.setattr(mcp_mod, "get_mcp_client", lambda: _Client())
        out = json.loads(catalog.list_mcp_tools.invoke({"server": "s"}))
        assert out["ok"] is False
        assert "ValueError: a" in out["error"]
        assert "RuntimeError: b" in out["error"]

    def test_call_mcp_tool_flattens_exception_group(self, monkeypatch):
        import json
        from harness.enums import ApprovalMode
        from harness.hitl import ToolCategory
        from harness.tools import catalog
        from harness.turn_scope import bind_turn_scope, make_turn_scope

        class _Boom(Exception):
            def __init__(self):
                super().__init__("outer")
                self.exceptions = (OSError("down"),)

        class _Client:
            def list_server_names(self):
                return ["s"]

            def classify_tool(self, *a, **k):
                return ToolCategory.READ

            def validate_tool_arguments(self, *a, **k):
                return None

            def call_tool(self, *a, **k):
                raise _Boom()

        import harness.tools.mcp_client as mcp_mod

        monkeypatch.setattr(mcp_mod, "get_mcp_client", lambda: _Client())
        with bind_turn_scope(
            make_turn_scope(
                session_id="mcp-err",
                user_id="u",
                approval_mode=ApprovalMode.AUTO,
                mcp_tools={"s": ["ping"]},
            )
        ):
            out = json.loads(
                catalog.call_mcp_tool.invoke(
                    {
                        "server": "s",
                        "tool_name": "ping",
                        "arguments_json": "{}",
                    }
                )
            )
        assert out["ok"] is False
        assert "OSError: down" in out["error"]


class TestLlmStreamUsage:
    def test_openrouter_factory_enables_stream_usage(self, monkeypatch):
        captured: dict = {}

        class _FakeChat:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def bind_tools(self, tools):
                return self

        monkeypatch.setattr("harness.llm.ChatOpenAI", _FakeChat)
        from harness.config import get_settings
        from harness.llm import OpenRouterChatFactory

        OpenRouterChatFactory(settings=get_settings()).create(tools=None)
        assert captured.get("stream_usage") is True
