@mock
Feature: Resume after streaming pause
  Immediate resume must see the awaiting checkpoint (OpenSearch refresh race).
  Double resume must not call MCP twice.

  Background:
    Given the harness API is reachable
    And a HITL session with user_id "qa-user-hitl-resume"

  Scenario: Pause on stream then resume immediately
    When I stream a turn that pauses for confirmation
    And I immediately fetch session state
    Then state matches the paused confirmation_id
    When I approve the confirmation
    Then the turn completes without a second MCP call on replay
    And no unexpected local session files exist
