@mock
Feature: Summarizer failure must not wipe F4
  Under single-shot compression the next overflow replaces F4 only when the
  summarizer succeeds. Timeout / reject must keep the prior note and still
  finish the user turn. These are the realistic durability bugs — not
  "quiet turns keep identical bytes while history keeps growing".

  Background:
    Given the harness API is reachable
    And a session configured for realistic compression with user_id "qa-user-summarizer"

  Scenario: Summarizer timeout keeps prior compressed note
    Given compression has happened once
    And I remember the current compressed note
    When the next summarizer call times out
    And I chat until the middle window overflows again
    Then the compressed note is unchanged from what I remembered
    And the user turn still completes

  Scenario: Inline schema in summarizer output is rejected
    Given compression has happened once
    And I remember the current compressed note
    When the summarizer returns a large JSON line
    And I chat until the middle window overflows again
    Then the compressed note is unchanged from what I remembered

  Scenario: Budget pressure sheds middle text but keeps F4
    Given compression has happened once
    When a turn would exceed the total context budget
    Then the compressed note is still non-empty
