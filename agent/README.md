# SuperSupport harness

## Tests

```bash
./scripts/run_tests.sh
# or: pip install -e ".[dev]" && pytest
```

Unit: MCP normalize / X25519 sealed creds / TurnScope→McpClient / checkpoint secret strip.
E2E: `POST /v1/sessions` → turn stream → HITL pause → resume with re-sent credentials.
