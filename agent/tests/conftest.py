from __future__ import annotations

import pytest

from harness.checkpoint_worker import CheckpointPersistWorker
from harness.config import reset_settings
from harness.history_worker import HistoryPersistWorker
from harness.ltm_worker import LtmUpdateWorker
from harness.session import HarnessSession
from harness.turn import TurnService
from tests.fakes import (
    InMemoryCheckpointRepository,
    InMemoryHistoryRepository,
    InMemoryResumeClaimRepository,
    InMemorySessionConfigRepository,
    InMemorySessionMemory,
    NullLtmRepository,
)


@pytest.fixture
def session_dir(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Isolate any leftover file paths under a temp dir."""
    root = tmp_path / "sessions_root"
    root.mkdir()
    monkeypatch.setenv("SESSION_DATA_DIR", str(root))
    reset_settings()
    return root


@pytest.fixture
def mcp_keypair(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Temp X25519 PEM under MCP_KEYS_DIR alias ``test-key``."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    keys = tmp_path / "mcp_keys"
    keys.mkdir()
    alias = "test-key"
    priv = X25519PrivateKey.generate()
    (keys / f"{alias}.pem").write_bytes(
        priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    monkeypatch.setenv("MCP_KEYS_DIR", str(keys))
    reset_settings()
    import harness.cipher as cipher_mod

    monkeypatch.setattr(cipher_mod, "_default_keys_dir", lambda: keys)
    return alias, keys


@pytest.fixture
def harness_session(session_dir, mcp_keypair) -> HarnessSession:
    _ = session_dir, mcp_keypair
    reset_settings()
    history = InMemoryHistoryRepository()
    checkpoint = InMemoryCheckpointRepository()
    memory = InMemorySessionMemory()
    ltm = NullLtmRepository()
    return HarnessSession(
        history=history,
        memory=memory,
        ltm=ltm,
        checkpoint=checkpoint,
        resume_claims=InMemoryResumeClaimRepository(),
        session_configs=InMemorySessionConfigRepository(),
        history_worker=HistoryPersistWorker(history),
        ltm_worker=LtmUpdateWorker(ltm),
        checkpoint_worker=CheckpointPersistWorker(checkpoint),
    )


@pytest.fixture
def fake_graph():
    from tests.fake_graph import FakeSupportAgentGraph

    return FakeSupportAgentGraph()


@pytest.fixture
def turn_service(harness_session: HarnessSession, fake_graph) -> TurnService:
    return TurnService(session=harness_session, graph=fake_graph)
