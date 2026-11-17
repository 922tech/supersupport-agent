@mock @gate1 @risk-read
Feature: Controlled setup seeds history and checkpoint
  World.apply creates the session then seeds ledger, history, and checkpoint
  so real-LLM cases can start mid-conversation.

  Background:
    Given the harness API is reachable
    And a controlled scenario
    And a controlled session:
      | key           | value             |
      | user_id       | qa-user-scen-seed |
      | middle_n      | 4                 |
      | approval_mode | confirm           |
      | mcp_tools     | all               |
    And the seed ledger:
      | key    | value | description |
      | ticket | T-9   | open ticket |
    And the seed history:
      | role      | content                         | turn_index |
      | user      | my ticket is T-9                | 0          |
      | assistant | noted, ticket T-9 is on file    | 0          |
    And the seed checkpoint:
      | key                 | value                                         |
      | status              | complete                                      |
      | turn_index          | 0                                             |
      | user_text           | my ticket is T-9                              |
      | reply               | noted, ticket T-9 is on file                  |
      | was_compressed      | true                                          |
      | compressed_through  | 0                                             |
      | compressed          | User reported ticket T-9; assistant acknowledged. |

  Scenario: Seeded world is visible through the API
    Then the scenario setup has user_id "qa-user-scen-seed"
    And the scenario session exists
    And the seed ledger key "ticket" equals "T-9"
    And seeded history has 2 messages
    And seeded history contains a user message with "T-9"
    And the seeded checkpoint status is "complete"
    And the seeded checkpoint was compressed
