@mock @smoke @final_frame
Feature: Final turn frame metadata
  After a turn finishes, history is persisted synchronously and the final
  frame carries turn_id plus usage / context-window fields.

  Background:
    Given the harness API is reachable
    And a session configured for realistic compression with user_id "qa-user-final-meta"

  Scenario: Stream final includes turn_id and context window
    When I stream a plain turn "hello from final-frame bdd"
    Then the stream final event has a non-empty turn_id
    And the stream final event has context window fields
    And the stream final event includes gateway cost
    And history contains the assistant row for that turn_id

  Scenario: Sync turn response includes the same final metadata
    When I send a plain turn "hello from sync final-frame bdd"
    Then the turn response has a non-empty turn_id
    And the turn response has context window fields
    And the turn response includes gateway cost
    And history contains the assistant row for that turn_id
