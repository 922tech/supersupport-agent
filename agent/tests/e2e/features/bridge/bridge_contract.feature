@bridge_contract
Feature: Agent bridge contract edge cases
  External reasoning agents are called through AgentBridgeClient.
  Finals are structured; reasoning events are separate. Invalid or failed
  finals are treated as approved. Canvas/agent runs are not resumable;
  stop is a local stub until the agent API gains cancel.

  Background:
    Given a controllable agent bridge client

  Scenario: Valid reject final is not approved
    When the bridge returns final:
      """
      {"approved": false, "feedback": {"wrong": "no cite", "right": "cite KB"}, "persist_history": false}
      """
    Then the bridge output approved is false
    And the bridge output feedback is JSON
    And the bridge output persist_history is false

  Scenario: Valid approve final may persist history content
    When the bridge returns final:
      """
      {"approved": true, "feedback": null, "persist_history": true, "history_content": "gate passed"}
      """
    Then the bridge output approved is true
    And the bridge output persist_history is true
    And the bridge output history_content is "gate passed"

  Scenario: Missing approved is treated as approved
    When the bridge returns final:
      """
      {"feedback": "noisy", "persist_history": true}
      """
    Then the bridge output approved is true

  Scenario: Non-bool approved is treated as approved
    When the bridge returns final:
      """
      {"approved": "yes", "feedback": "x"}
      """
    Then the bridge output approved is true

  Scenario: Nested structured envelope is parsed
    When the bridge returns final:
      """
      {"structured": {"approved": false, "feedback": "revise tone", "persist_history": false}}
      """
    Then the bridge output approved is false
    And the bridge output feedback equals "revise tone"

  Scenario: Plain string final is treated as approved with feedback
    When the bridge returns final text "all good"
    Then the bridge output approved is true
    And the bridge output feedback equals "all good"

  Scenario: Bridge client exception is treated as approved
    Given the bridge client will raise on run
    When I run the bridge for agent "gate-1" with phase "post_draft"
    Then the bridge output approved is true

  Scenario: Missing agent_id is treated as approved
    When I run the bridge with an empty agent_id and phase "post_draft"
    Then the bridge output approved is true

  Scenario: Stub bridge always approves
    Given the stub agent bridge client
    When I run the bridge for agent "any" with phase "pre_turn"
    Then the bridge output approved is true

  Scenario: Stop stub is safe and sets local abort
    When I stop the bridge
    Then the bridge local abort flag is set
    And stopping the bridge again does not raise

  Scenario: Stop before stream skips remaining reasoning events
    Given the bridge will emit events:
      | event  | message |
      | status | one     |
      | status | two     |
    And the bridge final is:
      """
      {"approved": true}
      """
    When I stop the bridge
    And I run the bridge for agent "gate-1" with phase "post_draft"
    Then recorded reasoning events count is 0
    And the bridge output approved is true

  Scenario: Reasoning events do not become the final payload
    When the bridge streams events:
      | event  | message           |
      | status | Checking rubric…  |
      | status | Still working…    |
    And the bridge final event is:
      """
      {"approved": false, "feedback": "too brief"}
      """
    Then recorded reasoning events count is 2
    And the bridge output approved is false
    And the bridge output feedback equals "too brief"

  Scenario: Input contract has no kwargs field
    When I build a bridge input for phase "post_draft" round 2 of 3
    Then the bridge inputs JSON has keys:
      | key         |
      | round       |
      | max_feedback_calls  |
      | phase       |
      | session_id  |
      | user_text   |
      | draft       |
      | context     |
    And the bridge inputs JSON does not have key "kwargs"
