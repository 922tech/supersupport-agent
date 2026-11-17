@mock
Feature: Session precision ledger
  The ledger is the per-session store for amounts, limits, names, and rules
  that must stay exact. It is not injected every turn — the agent opens it
  via tools. Bugs here look like silent data loss across compression or
  cross-session bleed in OpenSearch.

  Background:
    Given the harness API is reachable
    And a session configured for realistic compression with user_id "qa-user-ledger"

  Scenario: Set get and unset roundtrip
    When I store ledger key "policy_id" with value "PL-9921" and description "active policy number"
    Then ledger key "policy_id" still has value "PL-9921"
    When I unset ledger key "policy_id"
    Then ledger key "policy_id" is absent

  Scenario: Ledger is isolated per session
    Given I store ledger key "case_id" with value "A-100" and description "open case"
    When I create a second session with the same user_id
    Then ledger key "case_id" is absent in the second session

  Scenario: Ledger is not wiped by compression
    Given I store ledger key "deductible" with value "500" and description "annual deductible USD"
    When I chat until the middle window overflows
    Then ledger key "deductible" still has value "500"
