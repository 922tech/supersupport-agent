@mock @smoke
Feature: No local session files
  History, checkpoints, memory, and ledger must live in OpenSearch only.
  Any new file under SESSION_DATA_DIR after bootstrap is a regression.

  Scenario: File watch stays clean after bootstrap
    Given the harness API is reachable
    When I create a session with middle_n 4 and user_id "qa-user-files"
    Then no unexpected local session files exist
