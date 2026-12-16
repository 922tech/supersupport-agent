"""mem0 must not send OpenSearch through HTTP_PROXY."""

from __future__ import annotations

import os
from dataclasses import fields

from harness.config import Settings, get_settings
from harness.repos.ltm import Mem0LongTermMemoryRepository


def _settings(**overrides) -> Settings:
    s = get_settings()
    data = {f.name: getattr(s, f.name) for f in fields(s)}
    data.update(
        {
            "http_proxy": "http://host.docker.internal:1085",
            "opensearch_host": "opensearch",
            "opensearch_port": 9201,
            "opensearch_user": "admin",
            "opensearch_password": "pw",
            "opensearch_mem0_index": "mem0_memories",
        }
    )
    data.update(overrides)
    return Settings(**data)


def test_apply_network_env_keeps_opensearch_host_off_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "api.gapgpt.app,go,harness")
    monkeypatch.setenv("no_proxy", "api.gapgpt.app,go,harness")
    repo = Mem0LongTermMemoryRepository(
        _settings(
            opensearch_host="host.docker.internal",
            http_proxy="http://proxy:1085",
        )
    )
    repo._apply_network_env()
    no_proxy = os.environ["NO_PROXY"]
    assert "host.docker.internal" in no_proxy
    assert "127.0.0.1" in no_proxy
    assert "api.gapgpt.app" in no_proxy
    assert os.environ["HTTP_PROXY"] == "http://proxy:1085"


def test_apply_network_env_includes_docker_opensearch_service(monkeypatch):
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    repo = Mem0LongTermMemoryRepository(_settings(opensearch_host="opensearch"))
    repo._apply_network_env()
    assert "opensearch" in os.environ["NO_PROXY"]
