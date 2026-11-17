@mock @gate1 @risk-write @hitl
Feature: Mock write trajectory on controlled World
  Scripted [WRITE] must record call_mcp_tool on ScenarioTrace so Gate-2
  trajectory asserts can be proven without a live model.

  Background:
    Given the harness API is reachable
    And a controlled scenario
    And a controlled session:
      | key           | value                      |
      | user_id       | qa-user-scen-mock-traj     |
      | middle_n      | 4                          |
      | approval_mode | confirm                    |
      | mcp_tools     | qa-mcp:write_record        |

  Scenario: Pause records required MCP tool on the trace
    When the scenario user says "[WRITE] please write the record"
    Then the scenario is awaiting confirmation
    And the scenario trajectory required tool "call_mcp_tool"
