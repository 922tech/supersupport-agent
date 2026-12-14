"""Cooperative turn stop registry + API."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from harness.turn_cancel import (
    TurnCancelled,
    bind_turn_cancel,
    is_turn_stop_requested,
    raise_if_turn_cancelled,
    request_turn_stop,
)


def test_request_stop_no_active_turn():
    assert request_turn_stop("missing-session") is False


def test_bind_and_stop_signals_cancel():
    sid = "stop-sess-1"
    with bind_turn_cancel(sid) as ev:
        assert is_turn_stop_requested(sid) is False
        assert request_turn_stop(sid) is True
        assert ev.is_set()
        assert is_turn_stop_requested(sid) is True
        with pytest.raises(TurnCancelled):
            raise_if_turn_cancelled(sid)
    assert is_turn_stop_requested(sid) is False
    assert request_turn_stop(sid) is False


def test_stop_endpoint_sets_flag(monkeypatch):
    from api import main as api_main

    client = TestClient(api_main.app)
    sid = "api-stop-sess"
    with bind_turn_cancel(sid):
        r = client.post(f"/v1/sessions/{sid}/turn/stop")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] is True
        assert body["stopped"] is True
        assert is_turn_stop_requested(sid) is True

    r2 = client.post(f"/v1/sessions/{sid}/turn/stop")
    assert r2.status_code == 200
    assert r2.json()["stopped"] is False


def test_concurrent_stop_from_other_thread():
    sid = "race-sess"
    hit = {"cancelled": False}

    def runner():
        with bind_turn_cancel(sid):
            for _ in range(200):
                if is_turn_stop_requested(sid):
                    hit["cancelled"] = True
                    break
                time.sleep(0.005)

    t = threading.Thread(target=runner)
    t.start()
    time.sleep(0.02)
    assert request_turn_stop(sid) is True
    t.join(timeout=2)
    assert hit["cancelled"] is True
