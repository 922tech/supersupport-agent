@mock @gate1 @risk-write @hitl
Feature: Controlled HITL write-approve
  Controlled session via World; scripted [WRITE] pause/approve + trajectory.

  Background:
    Given the harness API is reachable
    And a controlled scenario
    And a controlled session:
      | key           | value                   |
      | user_id       | qa-user-scen-hitl-write |
      | middle_n      | 4                       |
      | approval_mode | confirm                 |
      | mcp_tools     | qa-mcp:write_record     |

  Scenario: Write pauses then approve invokes MCP
    When the scenario user says "[WRITE] please write the record"
    Then the scenario is awaiting confirmation
    And the scenario trajectory required tool "call_mcp_tool"
    When I scenario-approve the confirmation
    Then the scenario checkpoint is complete
    And the scenario MCP write was invoked
