# E2E Behave suite

Full soak plan (mock → real LLM, edge cases): [`e2e_test_scenario.md`](e2e_test_scenario.md).

Standard Behave layout (see https://behave.readthedocs.io/en/latest/gherkin/):

```text
tests/e2e/
  behave.ini
  features/
    environment.py          # hooks
    steps/                  # all step defs (shared)
    bootstrap/*.feature     # scenario groups by domain
    compression/*.feature
    ledger/*.feature
    memory/*.feature
    hitl/*.feature
    housekeeping/*.feature
  support/                  # helpers (not auto-loaded as steps)
```

Behave requires one `steps/` next to the feature tree. Feature files may sit in
subfolders named by scenario domain; do **not** put a separate `steps/` in each
subfolder unless you run `behave` once per folder.

## Run

From `agent/`:

```bash
pip install -e '.[dev]'   # includes behave
cd tests/e2e
behave -D llm=mock -D base_url=http://127.0.0.1:8080 -D middle_n=4
behave -D llm=real -D base_url=http://127.0.0.1:8080 --tags=@real
behave features/compression --tags=@mock
behave --dry-run
```

Tags: `@mock` (phase 1, required), `@real` (phase 2), `@slow`, `@wip`.
