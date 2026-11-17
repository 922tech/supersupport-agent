@mock @gate1 @risk-read
Feature: Declarative YAML controlled setup
  Load ScenarioCase from YAML and apply via World.

  Background:
    Given the harness API is reachable

  Scenario: YAML file seeds ledger history and checkpoint
    Given the controlled scenario from "scenarios/cases/setup_seed.yaml"
    Then the scenario setup has user_id "qa-user-scen-seed-yaml"
    And the scenario session exists
    And the seed ledger key "ticket" equals "T-9"
    And seeded history has 2 messages
    And seeded history contains a user message with "T-9"
    And the seeded checkpoint status is "complete"
    And the seeded checkpoint was compressed
