"""Controllable AgentBridgeClient for Behave bridge contract scenarios."""

from __future__ import annotations

from typing import Any

from harness.bridge import (
    AgentBridgeClient,
    BridgeInput,
    BridgeOutput,
    BridgeRunHandle,
    EventCallback,
)


class FakeAgentBridgeClient(AgentBridgeClient):
    """Scripted finals / events / errors for BDD."""

    def __init__(self) -> None:
        self.raise_on_run = False
        self.final_payload: Any = {"approved": True}
        self.stream_events: list[dict[str, Any]] = []
        self.recorded_events: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self.stopped = False
        self._abort = False

    def script_final(self, payload: Any) -> None:
        self.final_payload = payload
        self.raise_on_run = False

    def script_events(self, events: list[dict[str, Any]]) -> None:
        self.stream_events = list(events)

    def run(
        self,
        agent_id: str,
        bridge_input: BridgeInput,
        *,
        stream: bool = True,
        on_event: EventCallback | None = None,
        user_id: str | None = None,
        execution: str = "jit",
    ) -> BridgeOutput:
        self.calls.append(
            {
                "agent_id": agent_id,
                "input": bridge_input.to_inputs(),
                "stream": stream,
                "user_id": user_id,
                "execution": execution,
            }
        )
        if not (agent_id or "").strip():
            return BridgeOutput(approved=True, raw={"error": "missing agent_id"})
        if self.raise_on_run:
            # Mirror AzmAgentBridgeClient: errors → approved
            return BridgeOutput(approved=True, raw={"error": "bridge_run_failed"})

        for ev in self.stream_events:
            if self._abort:
                break
            self.recorded_events.append(ev)
            if on_event is not None:
                on_event(ev)

        if self._abort:
            return BridgeOutput(approved=True, raw={"aborted": True})
        return BridgeOutput.from_payload(self.final_payload)

    def stop(self, handle: BridgeRunHandle | None = None) -> None:
        self.stopped = True
        self._abort = True
