@mock
Feature: Chained HITL and supersede
  Cover ordering bugs that unit tests already pin, under real workers.

  Background:
    Given the harness API is reachable
    And a HITL session with user_id "qa-user-hitl-chain"

  Scenario: Approve into a second write pause
    When I stream a chained write turn that pauses for confirmation
    And approving causes another write pause
    Then the previous confirmation is complete before the new awaiting checkpoint

  Scenario: New user turn supersedes a pending confirmation
    When I stream a turn that pauses for confirmation
    And I start a new turn with different text
    Then resuming the old confirmation_id reports superseded
