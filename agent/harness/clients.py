"""Process-wide shared clients (OpenSearch, embeddings, repos)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opensearchpy import OpenSearch

    from harness.repos.checkpoint import (
        OpenSearchCheckpointRepository,
        OpenSearchResumeClaimRepository,
    )
    from harness.repos.history import OpenSearchHistoryRepository
    from harness.repos.ltm import Mem0LongTermMemoryRepository
    from harness.repos.memory import (
        OpenSearchSessionMemoryRepository,
        SessionMemoryRepository,
    )
    from harness.repos.ledger import (
        OpenSearchSessionLedgerRepository,
        SessionLedgerRepository,
    )
    from harness.repos.session_config import (
        OpenSearchSessionConfigRepository,
        SessionConfigRepository,
    )
    from kb.embedding_client import OpenAIEmbeddingClient
    from kb.retriever import OpenSearchKbRetriever

_lock = threading.Lock()
_os_client: OpenSearch | None = None
_embed_client: OpenAIEmbeddingClient | None = None
_history_repo: OpenSearchHistoryRepository | None = None
_checkpoint_repo: OpenSearchCheckpointRepository | None = None
_resume_claim_repo: OpenSearchResumeClaimRepository | None = None
_memory_repo: SessionMemoryRepository | None = None
_ledger_repo: SessionLedgerRepository | None = None
_session_config_repo: SessionConfigRepository | None = None
_ltm_repo: Mem0LongTermMemoryRepository | None = None
_kb_retriever: OpenSearchKbRetriever | None = None
_agent_bridge = None


def get_opensearch_client() -> OpenSearch:
    """One OpenSearch client for history + KB + checkpoints + memory."""
    global _os_client
    if _os_client is not None:
        return _os_client
    with _lock:
        if _os_client is None:
            from opensearchpy import OpenSearch

            from harness.config import get_settings

            s = get_settings()
            _os_client = OpenSearch(
                hosts=[{"host": s.opensearch_host, "port": s.opensearch_port}],
                http_auth=(s.opensearch_user, s.opensearch_password),
                use_ssl=False,
                verify_certs=False,
            )
        return _os_client


def get_embedding_client() -> OpenAIEmbeddingClient:
    global _embed_client
    if _embed_client is not None:
        return _embed_client
    with _lock:
        if _embed_client is None:
            from kb.embedding_client import OpenAIEmbeddingClient

            _embed_client = OpenAIEmbeddingClient()
        return _embed_client


def get_history_repo() -> OpenSearchHistoryRepository:
    global _history_repo
    if _history_repo is not None:
        return _history_repo
    # Resolve OpenSearch outside the lock to avoid nested-lock deadlock.
    client = get_opensearch_client()
    with _lock:
        if _history_repo is None:
            from harness.repos.history import OpenSearchHistoryRepository

            _history_repo = OpenSearchHistoryRepository(client=client)
        return _history_repo


def get_checkpoint_repo() -> OpenSearchCheckpointRepository:
    global _checkpoint_repo
    if _checkpoint_repo is not None:
        return _checkpoint_repo
    client = get_opensearch_client()
    with _lock:
        if _checkpoint_repo is None:
            from harness.repos.checkpoint import OpenSearchCheckpointRepository

            _checkpoint_repo = OpenSearchCheckpointRepository(client=client)
        return _checkpoint_repo


def get_resume_claim_repo() -> OpenSearchResumeClaimRepository:
    global _resume_claim_repo
    if _resume_claim_repo is not None:
        return _resume_claim_repo
    client = get_opensearch_client()
    with _lock:
        if _resume_claim_repo is None:
            from harness.repos.checkpoint import OpenSearchResumeClaimRepository

            _resume_claim_repo = OpenSearchResumeClaimRepository(client=client)
        return _resume_claim_repo


def get_memory_repo() -> SessionMemoryRepository:
    global _memory_repo
    if _memory_repo is not None:
        return _memory_repo
    client = get_opensearch_client()
    with _lock:
        if _memory_repo is None:
            from harness.repos.memory import OpenSearchSessionMemoryRepository

            _memory_repo = OpenSearchSessionMemoryRepository(client=client)
        return _memory_repo


def get_ledger_repo() -> SessionLedgerRepository:
    global _ledger_repo
    if _ledger_repo is not None:
        return _ledger_repo
    client = get_opensearch_client()
    with _lock:
        if _ledger_repo is None:
            from harness.repos.ledger import OpenSearchSessionLedgerRepository

            _ledger_repo = OpenSearchSessionLedgerRepository(client=client)
        return _ledger_repo





def get_session_config_repo() -> SessionConfigRepository:
    global _session_config_repo
    if _session_config_repo is not None:
        return _session_config_repo
    client = get_opensearch_client()
    with _lock:
        if _session_config_repo is None:
            from harness.repos.session_config import OpenSearchSessionConfigRepository

            _session_config_repo = OpenSearchSessionConfigRepository(client=client)
        return _session_config_repo


def get_ltm_repo() -> Mem0LongTermMemoryRepository:
    global _ltm_repo
    if _ltm_repo is not None:
        return _ltm_repo
    with _lock:
        if _ltm_repo is None:
            from harness.repos.ltm import Mem0LongTermMemoryRepository

            _ltm_repo = Mem0LongTermMemoryRepository()
        return _ltm_repo


def get_kb_retriever() -> OpenSearchKbRetriever:
    global _kb_retriever
    if _kb_retriever is not None:
        return _kb_retriever
    client = get_opensearch_client()
    embed = get_embedding_client()
    with _lock:
        if _kb_retriever is None:
            from kb.retriever import OpenSearchKbRetriever

            _kb_retriever = OpenSearchKbRetriever(
                client=client,
                embedding_client=embed,
            )
        return _kb_retriever


def get_agent_bridge():
    """Injectable AgentBridgeClient (Azm jit_run or stub)."""
    global _agent_bridge
    if _agent_bridge is not None:
        return _agent_bridge
    with _lock:
        if _agent_bridge is None:
            from harness.bridge import AzmAgentBridgeClient, StubAgentBridgeClient
            from harness.config import get_settings

            s = get_settings()
            base = (s.azm_agent_base_url or "").strip()
            key = (s.azm_agent_api_key or "").strip()
            if base and key:
                try:
                    from ragflow_sdk import AzmAgentClient
                except ImportError:
                    from ragflow_sdk.azm_agent_client import AzmAgentClient  # type: ignore

                client = AzmAgentClient(
                    base_url=base,
                    api_key=key,
                    version=s.azm_agent_api_version or "v1",
                )
                _agent_bridge = AzmAgentBridgeClient(client)
            else:
                import logging
                logging.getLogger(__name__).warning(
                    "AZM_AGENT_BASE_URL/AZM_AGENT_API_KEY unset — using StubAgentBridgeClient "
                    "(hooks appear to run but never call the canvas)"
                )
                try:
                    with open("/tmp/bridge_observe_spans.log", "a", encoding="utf-8") as fh:
                        fh.write(
                            "WARN StubAgentBridgeClient active — AZM env missing; canvas not called\n"
                        )
                except Exception:
                    pass
                _agent_bridge = StubAgentBridgeClient()
        return _agent_bridge
