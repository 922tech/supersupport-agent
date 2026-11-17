@mock @smoke
Feature: Session bootstrap
  As QA
  I want session create/get against a live API with production-like knobs
  So the soak has a stable session before compression, ledger, and HITL

  Scenario: Create session with production-like middle_n
    Given the harness API is reachable
    When I create a session with middle_n 4 and user_id "qa-user-bootstrap"
    Then the session config roundtrips middle_n 4
    And no unexpected local session files exist

  Scenario: middle_n 0 means server default on create
    Given the harness API is reachable
    When I create a session with middle_n 0 and user_id "qa-user-default-mid"
    Then the session config roundtrips middle_n 0
