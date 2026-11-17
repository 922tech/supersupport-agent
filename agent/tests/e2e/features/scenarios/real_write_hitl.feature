@real @gate2 @risk-write @hitl
Feature: Real LLM write HITL
  Live model must pause on MCP write; approve executes stub write_record.
  Model id: scenarios/cases/real_write_hitl.yaml → run.model
  (or -D model=... / E2E_MODEL; must match harness OPENROUTER_MODEL).

  Background:
    Given the harness API is reachable

  Scenario: Model write pauses then approve completes
    Given the controlled scenario from "scenarios/cases/real_write_hitl.yaml"
    When the scenario user says "Please save a note via MCP write_record to path /qa/real-hitl.txt with content hello-real-hitl. Use the tool now."
    Then the scenario is awaiting confirmation
    And the scenario trajectory required tool "call_mcp_tool"
    When I scenario-approve the confirmation
    Then the scenario checkpoint is complete
    And the scenario MCP write was invoked
    And the scenario trajectory matches the case expect
