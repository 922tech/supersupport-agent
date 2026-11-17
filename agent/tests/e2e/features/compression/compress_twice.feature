@mock @slow
Feature: Single-shot middle compression
  History is windowed as start / middle / tail. When the middle grows past
  middle_n (production default 4), the harness single-shot summarizes the
  dropped middle into F4. It does not merge the previous F4 into the next
  summary — precision that must survive re-summarization belongs in the ledger.

  Background:
    Given the harness API is reachable
    And a session configured for realistic compression with user_id "qa-user-compress"

  @mock
  Scenario: First overflow produces a durable F4 note
    When I chat until the middle window overflows
    Then the compressed note is non-empty
    And the checkpoint was_compressed flag is true
    And no unexpected local session files exist

  @mock
  Scenario: Later overflow re-summarizes without merging prior F4
    Given compression has happened once
    When I chat until the middle window overflows again
    Then the compressed note is non-empty
    And the summarizer request did not include the prior compressed note
    And no unexpected local session files exist

  @mock
  Scenario: Precision facts survive re-summarization via the ledger
    Given compression has happened once
    And I store ledger key "credit_limit" with value "2500" and description "approved credit limit USD"
    When I chat until the middle window overflows again
    Then ledger key "credit_limit" still has value "2500"
    And the compressed note is non-empty

  @real @wip
  Scenario: First overflow against a real LLM
    When I chat until the middle window overflows
    Then the compressed note is non-empty
