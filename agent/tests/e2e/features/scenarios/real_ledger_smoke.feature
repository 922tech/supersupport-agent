@real @gate2 @risk-read
Feature: Real LLM ledger smoke
  First controlled @real soak — World seeds ledger, live model answers once.

  Put the model id in scenarios/cases/real_ledger_smoke.yaml -> run.model
  (or override with -D model=... / E2E_MODEL). Same value as harness OPENROUTER_MODEL.

  Background:
    Given the harness API is reachable

  Scenario: Seeded ticket survives a real turn
    Given the controlled scenario from "scenarios/cases/real_ledger_smoke.yaml"
    Then the seed ledger key "ticket" equals "T-REAL-42"
    When the scenario user says "What is my ticket number? Use the ledger."
    Then the scenario reply is non-empty
    And the scenario checkpoint is complete
    And the seed ledger key "ticket" equals "T-REAL-42"
    And the scenario trajectory required tool "ledger_get"
    And the scenario trajectory matches the case expect
