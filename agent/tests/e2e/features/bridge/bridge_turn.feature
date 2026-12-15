@wip @bridge_turn @mock
Feature: Agent bridge turn edge cases
  Pre-turn hook and post-draft bridge on the harness turn path.
  These scenarios need graph/hook wiring; tagged @wip until P0/P1 land.

  Background:
    Given the harness API is reachable
    And a bridge-enabled session with user_id "qa-user-bridge"

  Scenario: No post_draft bridge configured ends like today
    Given post_draft bridge is disabled
    When I stream a normal turn "hello"
    Then the turn completes without a bridge round
    And history has no bridge final row

  Scenario: Post-draft approve ends the turn
    Given post_draft bridge agent "qa-gate" will approve
    When I stream a turn that produces a draft without tools
    Then the turn completes
    And bridge round count is 1

  Scenario: Post-draft reject loops then approve
    Given post_draft bridge agent "qa-gate" will reject once then approve
    When I stream a turn that produces a draft without tools
    Then bridge round count is 2
    And the agent received System feedback before the second draft
    And the turn completes

  Scenario: Max rounds exhausted accepts last draft
    Given post_draft max_feedback_calls is 2
    And post_draft bridge agent "qa-gate" always rejects with feedback "again"
    When I stream a turn that produces a draft without tools
    Then bridge round count is 2
    And the turn completes with the last draft
    And no further bridge call is made

  Scenario: Empty feedback on reject ends by default
    Given post_draft empty_feedback policy is "end"
    And post_draft bridge agent "qa-gate" rejects with empty feedback
    When I stream a turn that produces a draft without tools
    Then bridge round count is 1
    And the turn completes

  Scenario: Invalid bridge final is treated as approve
    Given post_draft bridge agent "qa-gate" returns invalid final "{}"
    When I stream a turn that produces a draft without tools
    Then the turn completes
    And bridge round count is 1

  Scenario: Bridge client error is treated as approve
    Given post_draft bridge agent "qa-gate" will error
    When I stream a turn that produces a draft without tools
    Then the turn completes
    And bridge round count is 1

  Scenario: persist_history false drops workflow body from history
    Given post_draft bridge agent "qa-gate" approves with persist_history false
    When I stream a turn that produces a draft without tools
    Then the turn completes
    And history has no bridge final row

  Scenario: persist_history true writes workflow final once at commit
    Given post_draft bridge agent "qa-gate" approves with persist_history true and history_content "audit ok"
    When I stream a turn that produces a draft without tools
    Then the turn completes
    And history contains bridge final content "audit ok"
    And reasoning status events are not history rows

  Scenario: Reject persist_history tags flush only at turn finish
    Given post_draft bridge agent "qa-gate" rejects once with persist_history true then approves
    When I stream a turn that produces a draft without tools
    Then no history bridge row exists before turn complete
    And after turn complete history includes the persisted bridge finals

  Scenario: LTM ignores persist_history
    Given LTM is enabled for the session
    And post_draft bridge agent "qa-gate" approves with persist_history true
    When I stream a turn that produces a draft without tools
    Then LTM enqueue contains only user and assistant reply

  Scenario: Pre-turn error continues into the agent
    Given pre_turn bridge agent "qa-prep" will error
    When I stream a turn "hello"
    Then the agent still ran
    And the turn completes

  Scenario: Pre-turn reject with abort_turn skips the agent
    Given pre_turn on_reject is "abort_turn"
    And pre_turn bridge agent "qa-prep" rejects with feedback "blocked"
    When I stream a turn "hello"
    Then the agent did not run
    And the turn completes with an abort notice

  Scenario: Pre-turn is not part of the post_draft reject loop
    Given pre_turn bridge agent "qa-prep" rejects with continue policy
    And post_draft bridge agent "qa-gate" will approve
    When I stream a turn that produces a draft without tools
    Then pre_turn bridge round count is 1
    And post_draft bridge round count is 1

  Scenario: Turn cancel aborts harness and bridge
    Given post_draft bridge agent "qa-gate" is slow
    When I start streaming a turn that will hit the bridge
    And I cancel the turn
    Then the bridge stop was invoked
    And the harness loop is not still running

  Scenario: External bridge run is not resumed after crash
    Given a running checkpoint mid post_draft bridge wait
    When the turn is restored after process restart
    Then the harness does not reattach the previous bridge child
    And it either starts a fresh bridge call or accepts the draft per on_error

  Scenario: HITL pause happens before post_draft bridge
    Given MCP write will require confirmation
    When I stream a turn that calls a write tool then would draft
    Then the turn is awaiting confirmation
    And the post_draft bridge was not called yet

  Scenario: After reject the agent may call tools again
    Given post_draft bridge agent "qa-gate" rejects once then approve
    And the model will call a tool on the revise pass
    When I stream a turn that first drafts then revises with a tool
    Then a tool round occurred after the first bridge reject
    And bridge round count is 2

  Scenario: Feedback injected to the agent is System role
    Given post_draft bridge agent "qa-gate" rejects once with feedback "add citation" then approves
    When I stream a turn that produces a draft without tools
    Then in-turn bridge feedback messages use the System role
    And agent-visible text does not contain the word "judge"

  Scenario: Context pack honors n_last_turns and include
    Given post_draft context n_last_turns is 2 and include is only "user,assistant"
    When the post_draft bridge is invoked
    Then bridge input context messages include at most 2 turn groups
    And bridge input context messages have no tool role rows

  Scenario: Huge n_last_turns override is clamped
    Given turn override n_last_turns is 9999
    When the post_draft bridge is invoked
    Then bridge input n_last_turns is clamped to the harness max
