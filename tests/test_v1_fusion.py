"""Comprehensive v1.0.0 test suite: declarative policy + task_shift, model health, critique_gate, and version hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


class _V1StubContext:
    """Minimal Hermes-compatible plugin context supporting `ctx.llm.complete_structured`."""

    def __init__(self, settings: dict[str, Any] | None = None, llm: Any = None) -> None:
        self._settings = dict(settings or {})
        self._state: dict[str, Any] = {}
        self.hooks: dict[str, Any] = {}
        self.middleware: dict[str, Any] = {}
        self.tools: dict[str, Any] = {}
        self.commands: dict[str, Any] = {}
        self.aux_tasks: dict[str, dict[str, Any]] = {}
        self.delegation_providers: list[Any] = []
        self.llm = llm

    def get_config(self, key: str, default: Any = None) -> Any:
        return self._settings.get(key, default)

    def set_config(self, key: str, value: Any) -> None:
        self._settings[key] = value

    def has_capability(self, cap: str) -> bool:
        return cap in ("llm.model_override", "llm.provider_override")

    @property
    def state(self) -> "_V1StubContext":
        return self

    def get(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._state[key] = value

    def register_auxiliary_task(self, name: str, **kwargs: Any) -> None:
        self.aux_tasks[name] = dict(kwargs)

    def register_delegation_provider(self, provider: Any) -> None:
        self.delegation_providers.append(provider)

    def register_skill(self, name: str, path: Any) -> None:
        del name, path

    def register_tool(self, *, name: str, handler: Any, **kwargs: Any) -> None:
        self.tools[name] = (handler, kwargs)

    def register_hook(self, name: str, handler: Any) -> None:
        self.hooks[name] = handler

    def register_middleware(self, name: str, handler: Any) -> None:
        self.middleware[name] = handler

    def register_command(self, name: str, *, handler: Any, **kwargs: Any) -> None:
        self.commands[name] = (handler, kwargs)


def _mock_systemone_opener(answers: dict[str, Any]):
    raw = json.dumps(
        {
            "model": "microsoft-decision-1.1",
            "answers": answers,
            "usage": {"input_tokens": 110, "output_tokens": 0},
        }
    ).encode("utf-8")

    class _Resp:
        status = 200
        headers = {"Content-Type": "application/json"}

        def read(self) -> bytes:
            return raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Opener:
        def open(self, req: Any, timeout: float | None = None):
            del req, timeout
            return _Resp()

    return lambda _h: _Opener()


def test_v100_version_single_source_of_truth_and_public_identity(pkg):
    """Verify `_version.__version__`, `plugin.yaml`, `compat.user_agent()`, banner, and public identity."""
    manifest_txt = (ROOT / "plugin.yaml").read_text(encoding="utf-8")
    ver_m = re.search(r'^version:\s*["\']?([^"\'\n]+)["\']?\s*$', manifest_txt, re.MULTILINE)
    auth_m = re.search(r'^author:\s*["\']?([^"\'\n]+)["\']?\s*$', manifest_txt, re.MULTILINE)
    assert ver_m is not None and auth_m is not None
    assert pkg.__version__ == "1.1.0"
    assert ver_m.group(1).strip() == pkg.__version__
    assert auth_m.group(1).strip() == "J.R. Cruciani"
    assert "1.1.0" in pkg.compat.user_agent()

    license_txt = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "J.R. Cruciani" in license_txt

    ctx = _V1StubContext({"mode": "shadow"})
    status_out = pkg.ledger.handle_slash_command(ctx, "status")
    assert f"Trismegistus v{pkg.__version__}" in status_out
    assert "policy=1.1.0" in status_out


def test_v100_declarative_policy_validation_failopen_and_rule_ids(pkg):
    """Bundled policy validates cleanly; bad custom policy fails open; triage populates `rule_id` and `policy_version`."""
    default_pol = pkg.policy.load_default_policy()
    assert default_pol.policy_version == "1.1.0"
    assert "task_shift" in default_pol.dimensions
    assert len(default_pol.fast_path_rules) >= 4

    # Invalid policy (fast-path effort below System-2) must raise PolicyValidationError
    bad_payload = {
        "schema_version": 1,
        "policy_version": "bad-1",
        "dimensions": ["tier", "effort", "trap_risk", "needs_plan"],
        "fast_path_rules": [
            {"rule_id": "fp.bad", "kind": "stacktrace_debug", "effort": "low"}
        ],
    }
    try:
        pkg.policy.validate_policy_dict(bad_payload)
        raise AssertionError("Expected PolicyValidationError for fast-path effort='low'")
    except pkg.policy.PolicyValidationError:
        pass

    # Invalid custom policy file on disk must fail open cleanly to bundled default
    with tempfile.TemporaryDirectory() as td:
        bad_file = Path(td) / "bad_policy.json"
        bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
        ctx_bad = _V1StubContext({"policy_path": str(bad_file)})
        loaded, warn = pkg.policy.load_active_policy(ctx_bad)
        assert loaded.policy_version == default_pol.policy_version
        assert warn is not None and "falling back" in warn

    # Fast-path rule_id tracing
    ctx_fp = _V1StubContext({"mode": "tier_and_effort", "fast_path_enabled": True})
    stack_msg = "Fix this crash:\n```\nTraceback (most recent call last):\n  File 'a.py', line 1\nValueError: boom\n```"
    v_fp = pkg.triage.run_turn_triage(ctx_fp, session_id="s-fp", user_message=stack_msg, model="gpt-5.4")
    assert v_fp.fast_pathed is True
    assert v_fp.policy_version == "1.1.0"
    assert v_fp.rule_id == "fp.stacktrace_debug"

    # Gate rule_id tracing (trap veto + s1 fast route + task_shift propagation)
    import unittest.mock

    ctx_live = _V1StubContext(
        {
            "mode": "tier_and_effort",
            "backend": "foundry_systemone",
            "foundry_endpoint": "https://fake.services.ai.azure.com",
            "use_calibrated_thresholds": False,
            "closed_loop_enabled": False,
        }
    )
    trap_answers = {
        "tier": {"type": "choice", "choice": "system1", "confidence": 0.94, "probabilities": {"system1": 0.94, "system2": 0.06}},
        "effort": {"type": "score", "score": 0.7, "confidence": 0.9},
        "trap_risk": {"type": "noul", "noul": 0.72},
        "needs_plan": {"type": "noul", "noul": 0.4},
        "task_shift": {"type": "noul", "noul": 0.82},
    }
    with unittest.mock.patch.object(pkg.backends, "read_secret", return_value="fake-key"):
        v_trap = pkg.triage.run_turn_triage(
            ctx_live,
            session_id="s-trap",
            user_message="Remove the mutex around the cache.",
            opener_factory=_mock_systemone_opener(trap_answers),
        )
    assert v_trap.effective_tier == "system2"
    assert v_trap.trap_blocked is True
    assert v_trap.rule_id == "gate.trap_veto"
    assert abs(v_trap.task_shift_prob - 0.82) < 1e-6


def test_v100_task_shift_mid_context_warm_cache_continuity(pkg):
    """Low `task_shift` holds the warm root model on mid-size contexts (12k..24k tok); high `task_shift` allows swap."""
    ctx = _V1StubContext(
        {
            "mode": "tier_and_effort",
            "warm_cache_hysteresis_enabled": True,
            "warm_cache_ttl_seconds": 270.0,
            "warm_cache_min_tokens": 24000,
        }
    )
    sid = "sess-task-shift"
    ctx.state.set(f"last_api_ts:{sid}", time.time() - 30.0)
    ctx.state.set(f"last_context_tokens:{sid}", 15000)  # between 12k mid-ctx and 24k full threshold
    ctx.state.set(f"last_applied_model:{sid}", "claude-opus-5.5")
    ctx.state.set(f"last_applied_effort:{sid}", "high")
    ctx.state.set(f"last_history_len:{sid}", 4)

    reg = pkg.modulation.TurnSessionRegistry()

    # Case A: low task_shift (continuing same task) -> holds warm root model
    v_cont = pkg.contracts.TriageVerdict(
        session_id=sid,
        raw_tier="system1",
        effective_tier="system1",
        effort_score=0.4,
        effective_effort="low",
        confidence=0.95,
        abstained=False,
        sticky_override=False,
        error_streak_override=False,
        needs_plan_prob=0.1,
        backend="foundry_systemone",
        decision_model="microsoft-decision-1.1",
        decision_latency_ms=100.0,
        policy_version="1.0.0",
        rule_id="route.s1_fast",
        task_shift_prob=0.12,
    )
    reg.put(sid, v_cont)
    req = {"model": "claude-opus-5.5", "messages": [{"role": "user", "content": "and rename foo to bar?"}]}
    out_cont = pkg.modulation.modulate_llm_request(
        ctx, reg, request=req, session_id=sid, provider="copilot", model="claude-opus-5.5", api_call_count=1
    )
    assert out_cont is not None
    assert out_cont["request"]["model"] == "claude-opus-5.5"
    assert v_cont.cache_held is True
    assert "task_continuity" in out_cont["reason"]

    # Case B: high task_shift (genuinely new quick task) -> swaps to fast S1 peer
    v_shift = pkg.contracts.TriageVerdict(
        session_id=sid,
        raw_tier="system1",
        effective_tier="system1",
        effort_score=0.4,
        effective_effort="low",
        confidence=0.96,
        abstained=False,
        sticky_override=False,
        error_streak_override=False,
        needs_plan_prob=0.05,
        backend="foundry_systemone",
        decision_model="microsoft-decision-1.1",
        decision_latency_ms=100.0,
        policy_version="1.0.0",
        rule_id="route.s1_fast",
        task_shift_prob=0.88,
    )
    reg.put(sid, v_shift)
    out_shift = pkg.modulation.modulate_llm_request(
        ctx, reg, request=req, session_id=sid, provider="copilot", model="claude-opus-5.5", api_call_count=1
    )
    assert out_shift is not None
    assert out_shift["request"]["model"] == "claude-haiku-5.5"
    assert v_shift.cache_held is False


def test_v100_health_circuit_breaker_modulation_execution_and_delegation(pkg):
    """Health tracker opens cooldown on entitlement/transient failures, skips degraded peers, and routes delegation fallback."""
    tracker = pkg.health.get_health_tracker()
    tracker.clear()

    # 1. Transient errors open circuit after 2 consecutive failures and half-open after cooldown
    t0 = 1000.0
    assert tracker.record_failure("copilot", "gpt-5.4-mini", category="rate_limit", now=t0) == 0.0
    assert tracker.is_healthy("copilot", "gpt-5.4-mini", now=t0 + 1.0)[0] is True
    cd = tracker.record_failure("copilot", "gpt-5.4-mini", category="rate_limit", now=t0 + 2.0)
    assert cd >= 60.0
    ok, why = tracker.is_healthy("copilot", "gpt-5.4-mini", now=t0 + 10.0)
    assert ok is False and "health_cooldown:rate_limit" in why
    ok_probe, why_probe = tracker.is_healthy("copilot", "gpt-5.4-mini", now=t0 + cd + 5.0)
    assert ok_probe is True and why_probe == "half_open_probe"
    tracker.record_success("copilot", "gpt-5.4-mini", now=t0 + cd + 6.0)
    assert tracker.is_healthy("copilot", "gpt-5.4-mini", now=t0 + cd + 7.0) == (True, "ok")

    # 2. Execution fail-open on 503 on swapped peer marks verdict + opens cooldown for next turn
    tracker.clear()
    verdict = pkg.contracts.TriageVerdict(
        session_id="s-health",
        raw_tier="system1",
        effective_tier="system1",
        effort_score=0.3,
        effective_effort="low",
        confidence=0.95,
        abstained=False,
        sticky_override=False,
        error_streak_override=False,
        needs_plan_prob=0.05,
        backend="foundry_systemone",
        decision_model="microsoft-decision-1.1",
        decision_latency_ms=90.0,
        policy_version="1.0.0",
        rule_id="route.s1_fast",
    )

    class _Err403(RuntimeError):
        status_code = 403

    calls: list[str] = []

    def _next_call(req: dict[str, Any]):
        calls.append(req["model"])
        if req["model"] == "claude-haiku-5.5":
            raise _Err403("model_not_supported")
        return {"ok": True, "model": req["model"]}

    res = pkg.modulation.execute_with_failopen(
        request={"model": "claude-haiku-5.5", "messages": []},
        original_request={"model": "claude-opus-5.5", "messages": []},
        next_call=_next_call,
        provider="copilot",
        verdict=verdict,
    )
    assert res["model"] == "claude-opus-5.5"
    assert calls == ["claude-haiku-5.5", "claude-opus-5.5"]
    assert verdict.skipped_model == "claude-haiku-5.5"
    assert verdict.fallback_reason == "failopen:entitlement"
    assert verdict.applied_model == "claude-opus-5.5"

    # Next turn in modulation skips `claude-haiku-5.5` BEFORE calling the provider!
    ctx = _V1StubContext({"mode": "tier_and_effort", "health_tracker_enabled": True})
    reg = pkg.modulation.TurnSessionRegistry()
    v2 = pkg.contracts.TriageVerdict(
        session_id="s-health-2",
        raw_tier="system1",
        effective_tier="system1",
        effort_score=0.3,
        effective_effort="low",
        confidence=0.96,
        abstained=False,
        sticky_override=False,
        error_streak_override=False,
        needs_plan_prob=0.05,
        backend="foundry_systemone",
        decision_model="microsoft-decision-1.1",
        decision_latency_ms=80.0,
        policy_version="1.0.0",
        rule_id="route.s1_fast",
    )
    reg.put("s-health-2", v2)
    mod_out = pkg.modulation.modulate_llm_request(
        ctx,
        reg,
        request={"model": "claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}]},
        session_id="s-health-2",
        provider="copilot",
        model="claude-opus-5.5",
        api_call_count=1,
    )
    assert mod_out is not None
    assert mod_out["request"]["model"] == "claude-opus-5.5"
    assert v2.skipped_model == "claude-haiku-5.5"
    assert "health_cooldown:entitlement" in v2.fallback_reason

    # 3. Delegation provider falls back when specialist is in cooldown
    tracker.record_failure("copilot", "gemini-3-flash-preview", category="entitlement")
    dp = pkg.delegation.TrismegistusDelegationProvider(ctx)
    route = dp.route_task({"goal": "find files", "cognitive_tier": "fast_scout"}, {})
    assert route["model"] == "gpt-5.4"
    assert "health_fallback(deep_code)" in route["label"]

    # 4. Ledger persistence + `/trismegistus health` & `/trismegistus policy`
    pkg.ledger.record_turn_completion(verdict=verdict, mode="tier_and_effort")
    pkg.ledger.record_turn_completion(verdict=v2, mode="tier_and_effort")
    audit = pkg.ledger.read_summary_stats(limit_recent=5)
    assert audit["skipped_models"].get("claude-haiku-5.5") == 2
    assert audit["rules_by_id"].get("route.s1_fast") == 2

    health_txt = pkg.ledger.handle_slash_command(ctx, "health")
    assert "claude-haiku-5.5" in health_txt
    assert "circuit=open" in health_txt
    policy_txt = pkg.ledger.handle_slash_command(ctx, "policy")
    assert "Version: 1.1.0" in policy_txt
    assert "Under-provisioning audit" in policy_txt


def test_v100_cross_family_critique_gate_preserves_root_and_blocks_only_on_blocking(pkg):
    """Cross-family critique selects opposite family, runs strictly one-shot, redacts secrets, and ignores minor nitpicks."""
    # Cross-family slot selection
    assert pkg.critique.select_cross_family_critic_slot("claude-opus-5.5") == ("trismegistus_critic_openai", "openai")
    assert pkg.critique.select_cross_family_critic_slot("gpt-5.4") == ("trismegistus_critic_claude", "claude")
    assert pkg.critique.select_cross_family_critic_slot("gemini-4-neon") == ("trismegistus_critic_claude", "claude")

    captured_calls: list[dict[str, Any]] = []

    class _FakeLLM:
        def __init__(self, response_obj: dict[str, Any] | Exception) -> None:
            self._resp = response_obj

        def complete_structured(self, **kwargs: Any):
            captured_calls.append(kwargs)
            if isinstance(self._resp, Exception):
                raise self._resp
            return SimpleNamespace(parsed=self._resp, model="gpt-5.4")

    # 1. Blocking defect triggers `action=continue` once, redacts secret, omits `temperature`, and never loops
    fake_blocking = _FakeLLM(
        {
            "verdict": "revise",
            "severity": "blocking",
            "summary": "Race condition on shared dict",
            "findings": [
                {
                    "path": "cache.py",
                    "issue": "Unsynchronized mutation of _entries",
                    "evidence": "self._entries[k] = v outside self._lock",
                }
            ],
        }
    )
    ctx = _V1StubContext(
        {
            "mode": "tier_and_effort",
            "verify_gate_enabled": False,
            "critique_gate_enabled": True,
            "critique_include_git_diff": False,
        },
        llm=fake_blocking,
    )
    pkg.register(ctx)
    assert "trismegistus_critic_openai" in ctx.aux_tasks
    assert "trismegistus_critic_claude" in ctx.aux_tasks

    # Trigger S2 fast-path turn via `pre_llm_call`
    sid = "s-crit-1"
    ctx.hooks["pre_llm_call"](
        session_id=sid,
        user_message=(
            "Fix race with ghp_123456789012345678901234567890123456:\n```\n"
            "Traceback (most recent call last):\n  File 'cache.py', line 9\nRuntimeError: race\n```"
        ),
        model="claude-opus-5.5",
    )
    # Modulate to record applied_model = claude-opus-5.5
    mw_out = ctx.middleware["llm_request"](
        request={"model": "claude-opus-5.5", "messages": [{"role": "user", "content": "fix"}]},
        session_id=sid,
        provider="copilot",
        model="claude-opus-5.5",
        api_call_count=1,
    )
    assert mw_out["request"]["model"] == "claude-opus-5.5"
    ctx.hooks["post_api_request"](session_id=sid, api_duration=1.2, usage={"input_tokens": 500, "output_tokens": 100})

    # First `pre_verify` runs critique_gate and returns blocking continue nudge
    nudge = ctx.hooks["pre_verify"](
        coding=True,
        attempt=0,
        final_response="Updated cache.py and worker.py, tests pass.",
        changed_paths=["cache.py", "worker.py"],
        session_id=sid,
        model="claude-opus-5.5",
    )
    assert nudge is not None
    assert nudge["action"] == "continue"
    assert "cache.py" in nudge["message"]
    assert len(captured_calls) == 1
    assert captured_calls[0]["task"] == "trismegistus_critic_openai"
    assert "temperature" not in captured_calls[0]
    assert "ghp_123456789012345678901234567890123456" not in captured_calls[0]["input"][0]["text"]

    # Second `pre_verify` on same turn is one-shot -> returns None without calling critic again
    nudge2 = ctx.hooks["pre_verify"](
        coding=True,
        attempt=1,
        final_response="Fixed lock acquisition and re-ran pytest.",
        changed_paths=["cache.py", "worker.py"],
        session_id=sid,
        model="claude-opus-5.5",
    )
    assert nudge2 is None
    assert len(captured_calls) == 1

    # Ledger recorded `critique_verdict == 'revise_blocking'`
    stats = pkg.ledger.read_summary_stats(limit_recent=5)
    assert stats["critiques_by_verdict"].get("revise_blocking") == 1
    assert stats["underprovisioning"]["critique_blocking"] == 1

    # 2. Minor nitpick does NOT block completion
    captured_calls.clear()
    ctx_minor = _V1StubContext(
        {
            "mode": "effort_only",
            "verify_gate_enabled": False,
            "critique_gate_enabled": True,
            "critique_include_git_diff": False,
        },
        llm=_FakeLLM({"verdict": "revise", "severity": "minor", "findings": [{"path": "a.py", "issue": "Rename var"}]}),
    )
    pkg.register(ctx_minor)
    ctx_minor.hooks["pre_llm_call"](
        session_id="s-minor",
        user_message="```\nTraceback (most recent call last):\n  File 'a.py', line 1\nKeyError: 'x'\n```",
        model="gpt-5.4",
    )
    res_minor = ctx_minor.hooks["pre_verify"](
        coding=True,
        attempt=0,
        final_response="Fixed KeyError and ran tests.",
        changed_paths=["a.py", "b.py"],
        session_id="s-minor",
        model="gpt-5.4",
    )
    assert res_minor is None
    assert captured_calls[0]["task"] == "trismegistus_critic_claude"

    # 3. Critic timeout fails open cleanly
    ctx_err = _V1StubContext(
        {
            "mode": "effort_only",
            "verify_gate_enabled": False,
            "critique_gate_enabled": True,
            "critique_include_git_diff": False,
        },
        llm=_FakeLLM(TimeoutError("critic timed out")),
    )
    pkg.register(ctx_err)
    ctx_err.hooks["pre_llm_call"](
        session_id="s-err",
        user_message="```\nTraceback (most recent call last):\n  File 'a.py', line 1\nKeyError: 'x'\n```",
        model="claude-sonnet-5.5",
    )
    assert (
        ctx_err.hooks["pre_verify"](
            coding=True,
            attempt=0,
            final_response="Done.",
            changed_paths=["a.py", "b.py"],
            session_id="s-err",
            model="claude-sonnet-5.5",
        )
        is None
    )


def test_v100_legacy_v035_ledger_migration_and_readonly_audit(pkg):
    """Legacy v0.3.5 SQLite ledger without v1.0 columns audits cleanly read-only and migrates cleanly on write."""
    legacy_schema = """
    CREATE TABLE trismegistus_decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL NOT NULL,
        session_id TEXT NOT NULL,
        turn_id TEXT DEFAULT '',
        step_index INTEGER DEFAULT 1,
        mode TEXT NOT NULL,
        backend TEXT NOT NULL,
        decision_model TEXT NOT NULL,
        raw_tier TEXT NOT NULL,
        effective_tier TEXT NOT NULL,
        effort_score REAL NOT NULL,
        effective_effort TEXT NOT NULL,
        confidence REAL NOT NULL,
        abstained INTEGER NOT NULL,
        sticky_override INTEGER NOT NULL,
        error_streak_override INTEGER NOT NULL,
        wire_guarded INTEGER NOT NULL,
        trap_risk_prob REAL DEFAULT 0,
        trap_blocked INTEGER DEFAULT 0,
        step_paced INTEGER DEFAULT 0,
        decision_latency_ms REAL NOT NULL,
        decision_input_tokens INTEGER NOT NULL,
        applied_model TEXT NOT NULL,
        applied_effort TEXT NOT NULL,
        provider_duration_ms REAL DEFAULT 0,
        provider_input_tokens INTEGER DEFAULT 0,
        provider_output_tokens INTEGER DEFAULT 0,
        cache_read_tokens INTEGER DEFAULT 0,
        cache_write_tokens INTEGER DEFAULT 0,
        reasoning_tokens INTEGER DEFAULT 0,
        fast_pathed INTEGER DEFAULT 0,
        turn_outcome TEXT DEFAULT 'clean',
        calibration_source TEXT DEFAULT 'config',
        error TEXT DEFAULT ''
    );
    """
    db_path = pkg.compat.plugin_data_dir("trismegistus") / "ledger.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(legacy_schema)
        conn.execute(
            """
            INSERT INTO trismegistus_decisions (
                ts, session_id, turn_id, step_index, mode, backend, decision_model,
                raw_tier, effective_tier, effort_score, effective_effort,
                confidence, abstained, sticky_override, error_streak_override,
                wire_guarded, decision_latency_ms, decision_input_tokens,
                applied_model, applied_effort, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                "legacy-s1",
                "legacy-t1",
                1,
                "tier_and_effort",
                "foundry_systemone",
                "microsoft-decision-1.1",
                "system1",
                "system1",
                0.4,
                "low",
                0.95,
                0,
                0,
                0,
                0,
                105.0,
                400,
                "claude-haiku-5.5",
                "low",
                "",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    # 1. Read-only audit works on unmigrated v0.3.5 DB
    ro_report = pkg.ledger.audit_ledger_db(db_path)
    assert ro_report["total"] == 1
    assert ro_report["system1"] == 1
    assert ro_report["rules_by_id"] == {}

    # 2. Live write auto-migrates in place and preserves legacy row
    v_new = pkg.contracts.TriageVerdict(
        session_id="v1-s2",
        raw_tier="system2",
        effective_tier="system2",
        effort_score=3.4,
        effective_effort="xhigh",
        confidence=0.97,
        abstained=False,
        sticky_override=False,
        error_streak_override=False,
        needs_plan_prob=0.9,
        backend="foundry_systemone",
        decision_model="microsoft-decision-1.1",
        decision_latency_ms=112.0,
        applied_model="claude-opus-5.5",
        applied_effort="xhigh",
        policy_version="1.0.0",
        rule_id="route.s2_default",
        task_shift_prob=0.75,
    )
    pkg.ledger.record_turn_completion(verdict=v_new, mode="tier_and_effort")
    rw_report = pkg.ledger.read_summary_stats(limit_recent=5)
    assert rw_report["total"] == 2
    assert rw_report["rules_by_id"].get("route.s2_default") == 1


def test_v110_inline_image_marker_detection_and_unforwarded_blind_guard(pkg):
    """Inline `@image:` markers set `has_images`, ignore marker path length, and guard unforwarded local images."""
    import unittest.mock

    # 1. Local `@image:` path with short prose (<160 chars) + long cache path (>160 total chars)
    long_cache_path = "/tmp/cache/documents/native-inputs/" + ("a" * 64) + "/upload_demo.jpeg"
    local_img_msg = f"Focus the person walking in this photo\n@image:{long_cache_path}"
    assert len(local_img_msg) > 160

    _excerpt, meta = pkg.triage._extract_user_state(local_img_msg, 4000)
    assert meta["has_images"] is True
    assert meta["image_count"] == 1
    assert meta["image_refs"] == []
    assert meta["text_without_image_markers_len"] < 160

    # Even with multimodal Foundry backend, local `@image:` cannot be forwarded -> fast-path blind guard fires!
    ctx_fp = _V1StubContext(
        {
            "mode": "tier_and_effort",
            "backend": "foundry_systemone",
            "foundry_endpoint": "https://fake.services.ai.azure.com",
            "fast_path_enabled": True,
            "multimodal_triage_enabled": True,
            "use_calibrated_thresholds": False,
            "closed_loop_enabled": False,
        }
    )
    with unittest.mock.patch.object(pkg.backends, "read_secret", return_value="fake-key"):
        v_fp = pkg.triage.run_turn_triage(
            ctx_fp,
            session_id="s-inline-fp",
            user_message=local_img_msg,
            model="claude-opus-5.5",
        )
    assert v_fp.multimodal is True
    assert v_fp.fast_pathed is True
    assert v_fp.rule_id == "fp.multimodal_blind_guard"
    assert v_fp.effective_tier == "system2"
    assert v_fp.effective_effort == "high"
    assert v_fp.trap_blocked is True

    # 2. Local `@image:` with fast-path disabled -> remote backend sees has_images=True but empty image_refs -> gate vetoes S1!
    s1_answers = {
        "tier": {"type": "choice", "choice": "system1", "confidence": 0.96, "probabilities": {"system1": 0.96, "system2": 0.04}},
        "effort": {"type": "score", "score": 0.4, "confidence": 0.92},
        "trap_risk": {"type": "noul", "noul": 0.05},
        "needs_plan": {"type": "noul", "noul": 0.05},
        "task_shift": {"type": "noul", "noul": 0.40},
    }
    ctx_veto = _V1StubContext(
        {
            "mode": "tier_and_effort",
            "backend": "foundry_systemone",
            "foundry_endpoint": "https://fake.services.ai.azure.com",
            "fast_path_enabled": False,
            "multimodal_triage_enabled": True,
            "use_calibrated_thresholds": False,
            "closed_loop_enabled": False,
        }
    )
    with unittest.mock.patch.object(pkg.backends, "read_secret", return_value="fake-key"):
        v_veto = pkg.triage.run_turn_triage(
            ctx_veto,
            session_id="s-inline-veto",
            user_message=local_img_msg,
            model="claude-opus-5.5",
            opener_factory=_mock_systemone_opener(s1_answers),
        )
    assert v_veto.multimodal is True
    assert v_veto.fast_pathed is False
    assert v_veto.effective_tier == "system2"
    assert v_veto.trap_blocked is True
    assert v_veto.rule_id == "gate.multimodal_blind_veto"

    # 3. Safe HTTPS `@image:` IS forwarded to multimodal backend and allowed to route S1 when confident
    https_img_msg = "Check this icon @image:https://example.org/icon.png"
    _ex2, meta2 = pkg.triage._extract_user_state(https_img_msg, 4000)
    assert meta2["has_images"] is True
    assert len(meta2["image_refs"]) == 1
    assert meta2["image_refs"][0]["image_url"]["url"] == "https://example.org/icon.png"

    with unittest.mock.patch.object(pkg.backends, "read_secret", return_value="fake-key"):
        v_https = pkg.triage.run_turn_triage(
            ctx_fp,
            session_id="s-inline-https",
            user_message=https_img_msg,
            model="claude-opus-5.5",
            opener_factory=_mock_systemone_opener(s1_answers),
        )
    assert v_https.multimodal is True
    assert v_https.fast_pathed is False
    assert v_https.effective_tier == "system1"
    assert v_https.rule_id == "route.s1_fast"

    # 4. Non-marker strings (emails or bare `@image:`) do NOT falsely set has_images
    _ex3, meta3 = pkg.triage._extract_user_state("Contact ops@image:service or explain @image: syntax", 4000)
    assert meta3["has_images"] is False
    assert meta3["image_count"] == 0
    assert meta3["image_refs"] == []
