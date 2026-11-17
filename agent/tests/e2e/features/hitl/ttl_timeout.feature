@mock
Feature: Timed-out tool confirmation
  Lowered resume-claim TTL must complete the turn with a timed-out tool result.

  Background:
    Given the harness API is reachable
    And a HITL session with user_id "qa-user-hitl-ttl"

  Scenario: Approve after claim TTL
    When I stream a turn that pauses for confirmation
    And I approve after the resume claim TTL expires
    Then tool outcome is timed out, and the checkpoint is no longer awaiting
