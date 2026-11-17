@mock
Feature: Cross-session USER and AGENT memory
  USER.md and AGENT.md are keyed by user_id, not session_id. Empty or missing
  user_id must not fall back to a shared default user (cross-tenant bleed).

  Background:
    Given the harness API is reachable

  Scenario: AGENT.md follows user_id across sessions
    Given a session configured for realistic compression with user_id "qa-user-mem-a"
    When I write AGENT.md content "Prefer concise answers." for user_id "qa-user-mem-a"
    And I create a second session with user_id "qa-user-mem-a"
    Then AGENT.md for user_id "qa-user-mem-a" contains "Prefer concise answers."

  Scenario: Different user_id does not see the other AGENT.md
    Given a session configured for realistic compression with user_id "qa-user-mem-a"
    And I write AGENT.md content "Secret for A only." for user_id "qa-user-mem-a"
    When I create a second session with user_id "qa-user-mem-b"
    Then AGENT.md for user_id "qa-user-mem-b" does not contain "Secret for A only."

  Scenario: Memory write without user_id is rejected
    Given the harness API is reachable
    When I write AGENT.md without a user_id
    Then the memory API returns client error
