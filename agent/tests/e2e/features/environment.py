"""Behave hooks for harness runtime e2e."""

from __future__ import annotations

import sys
from pathlib import Path

# tests/e2e on sys.path so `support.*` imports resolve
_E2E_ROOT = Path(__file__).resolve().parents[1]
if str(_E2E_ROOT) not in sys.path:
    sys.path.insert(0, str(_E2E_ROOT))

from support.config import E2EConfig
from support.file_watch import FileWatch
from support.llm_guard import openrouter_base_looks_like_mock, resolve_openrouter_base_url
from support.scenario import ARTIFACTS, ScenarioTrace, slugify_id


def before_all(context) -> None:
    userdata = context.config.userdata
    context.e2e = E2EConfig.from_userdata(userdata)
    context.watch = FileWatch(context.e2e.watch_dirs)
    context.watch.snapshot()
    context.session_id = ""
    context.user_id = ""
    context.last_turn = None
    context.confirmation_id = ""
    context.compress_events = []
    context.checkpoint = None
    context.remembered_compressed = ""
    context.api = None


def before_scenario(context, scenario) -> None:
    context.session_id = ""
    context.user_id = ""
    context.last_turn = None
    context.confirmation_id = ""
    context.compress_events = []
    context.checkpoint = None
    context.remembered_compressed = ""
    context.first_session_id = ""
    context.second_session_id = ""
    context.case = None
    context.world = None
    context.scenario_name = scenario.name
    context.scenario_tags = list(scenario.effective_tags)
    context.trace = ScenarioTrace(scenario_id=slugify_id(scenario.name))
    tags = set(scenario.effective_tags)
    llm = context.e2e.llm
    if "real" in tags and llm != "real":
        scenario.skip("scenario tagged @real; run with -D llm=real")
    if "mock" in tags and llm == "mock":
        base = resolve_openrouter_base_url()
        if base and not openrouter_base_looks_like_mock(base):
            scenario.skip(
                "@mock needs harness OPENROUTER_BASE_URL on the e2e mock "
                f"(got {base!r})"
            )
    if "mock" in tags and llm == "real" and "real" not in tags:
        pass


def after_scenario(context, scenario) -> None:
    dump = str(context.config.userdata.get("dump_traces") or "").lower() in (
        "1",
        "true",
        "yes",
    )
    trace = getattr(context, "trace", None)
    failed = str(getattr(scenario, "status", "") or "") == "failed"
    if trace is not None and (failed or dump):
        path = ARTIFACTS / f"{trace.scenario_id or slugify_id(scenario.name)}.ndjson"
        try:
            trace.dump(path)
        except Exception:  # noqa: BLE001
            pass
    context.session_id = ""
    context.user_id = ""
    context.last_turn = None
    context.confirmation_id = ""
    context.checkpoint = None
    context.case = None
    context.trace = None


def after_all(context) -> None:
    if getattr(context, "api", None) is not None:
        try:
            context.api.close()
        except Exception:  # noqa: BLE001
            pass
    if getattr(context, "watch", None) is not None:
        context.watch.assert_no_new_files()
