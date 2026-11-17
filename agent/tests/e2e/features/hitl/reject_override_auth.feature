@mock
Feature: HITL reject, args, MCP fail, and auth
  Remaining resume edges that unit tests pin — now under live workers + stub MCP.

  Background:
    Given the harness API is reachable

  Scenario: Reject completes with USER_REJECTED and no MCP call
    And a HITL session with user_id "qa-user-hitl-reject"
    When I stream a turn that pauses for confirmation
    And I reject the confirmation
    Then the tool result is USER_REJECTED and MCP was not called
    And no unexpected local session files exist

  Scenario: Empty approve arguments keep the pending tool args
    And a HITL session with user_id "qa-user-hitl-empty-args"
    When I stream a turn that pauses for confirmation
    And I approve with empty arguments
    Then MCP received the pending write arguments

  Scenario: Non-empty override arguments reach MCP
    And a HITL session with user_id "qa-user-hitl-override"
    When I stream a turn that pauses for confirmation
    And I approve with override path "/qa/override" and content "overridden"
    Then MCP received path "/qa/override" and content "overridden"

  Scenario: MCP failure after claim still completes the checkpoint
    And a HITL session with user_id "qa-user-hitl-mcp-fail"
    When I stream a turn that pauses for confirmation
    And I approve while MCP will fail
    Then the turn completes with an MCP error tool result
    And replaying resume does not call MCP again

  Scenario: Resume without creds fails when the pause used MCP auth
    And a HITL session with user_id "qa-user-hitl-auth"
    When I stream a turn that pauses for confirmation with MCP auth
    And I approve without MCP credentials
    Then the resume reports a credentials error
