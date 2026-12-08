"""Tests for Trismegistus v0.3.0 SOTA precision & speed upgrades (Priorities 1, 2, and 3)."""

from __future__ import annotations

import email.message
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
import urllib.error

ROOT = Path(__file__).resolve().parent.parent


class _FakeHttpResp:
    def __init__(self, payload: dict, status: int = 200):
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status
        self.headers = {"Connection": "keep-alive"}

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_step_pacing_protects_synthesis_dense_reads_and_claude_cache(pkg):
    """Step pacing must restore full effort before synthesis (read_streak > max), on dense reads, and on Claude."""
    from test_pipeline import _StubPluginContext

    ctx = _StubPluginContext(
        config={
            "mode": "effort_only",
            "backend": "hermes_aux",
            "step_pacing_enabled": True,
            "step_pacing_max_reads": 2,
            "step_pacing_protect_claude_cache": True,
        },
        scripted_decisions=[
            {
                "tier": {"choice": "system2", "confidence": 0.97},
                "effort": {"score": 3.7, "confidence": 0.95},
                "trap_risk": {"noul": 0.70},
                "needs_plan": {"noul": 0.90},
            },
            {
                "tier": {"choice": "system2", "confidence": 0.97},
                "effort": {"score": 3.7, "confidence": 0.95},
                "trap_risk": {"noul": 0.70},
                "needs_plan": {"noul": 0.90},
            },
        ],
    )
    pkg.register(ctx)

    # 1. GPT-5.4 Responses: check constant cache-safe note (no variable float!)
    note = ctx.hooks["pre_llm_call"](
        session_id="ses_synth",
        user_message="Diagnose subtle deadlock across pool.py and worker.py",
        conversation_history=[],
        model="gpt-5.4",
    )
    assert note is not None
    assert "p=0." not in note["context"]

    # Read 1 (short, clean) -> paced to medium
    ctx.hooks["post_tool_call"](tool_name="read_file", result="1|class Pool: pass", status="ok", session_id="ses_synth")
    c2 = ctx.middleware["llm_request"](
        request={"model": "gpt-5.4", "input": []},
        session_id="ses_synth",
        provider="copilot",
        model="gpt-5.4",
        api_mode="codex_responses",
        api_call_count=2,
    )
    assert c2["request"]["reasoning"]["effort"] == "medium"

    # Read 2 (large >= 6000 chars) -> restores FULL xhigh BEFORE synthesis/patch!
    ctx.hooks["post_tool_call"](tool_name="read_file", result="x" * 6500, status="ok", session_id="ses_synth")
    c3 = ctx.middleware["llm_request"](
        request={"model": "gpt-5.4", "input": []},
        session_id="ses_synth",
        provider="copilot",
        model="gpt-5.4",
        api_mode="codex_responses",
        api_call_count=3,
    )
    assert c3["request"]["reasoning"]["effort"] == "xhigh"
    assert "step_paced" not in c3["reason"]

    # Read 3 (small again, but read_streak == 3 > max_paced_reads=2) -> STILL keeps full xhigh!
    ctx.hooks["post_tool_call"](tool_name="read_file", result="1|short", status="ok", session_id="ses_synth")
    c4 = ctx.middleware["llm_request"](
        request={"model": "gpt-5.4", "input": []},
        session_id="ses_synth",
        provider="copilot",
        model="gpt-5.4",
        api_mode="codex_responses",
        api_call_count=4,
    )
    assert c4["request"]["reasoning"]["effort"] == "xhigh"
    assert "step_paced" not in c4["reason"]

    # 2. Claude Sonnet 5: prompt-cache protection keeps effort steady mid-turn (no breakpoint invalidation)
    ctx.hooks["pre_llm_call"](
        session_id="ses_claude",
        user_message="Refactor multi-module auth boundaries safely",
        conversation_history=[],
        model="claude-sonnet-5",
    )
    ctx.hooks["post_tool_call"](tool_name="read_file", result="1|def auth(): pass", status="ok", session_id="ses_claude")
    c_claude = ctx.middleware["llm_request"](
        request={"model": "claude-sonnet-5", "messages": []},
        session_id="ses_claude",
        provider="copilot",
        model="claude-sonnet-5",
        api_mode="chat_completions",
        api_call_count=2,
    )
    assert c_claude["request"]["reasoning_effort"] == "xhigh"
    assert "step_paced" not in c_claude["reason"]


def test_read_only_file_containing_error_text_never_triggers_err_streak(pkg):
    """Reading source code or JSON containing literal '\"error\":' must NEVER increment err_streak."""
    from test_pipeline import _StubPluginContext

    ctx = _StubPluginContext(
        config={"mode": "effort_only", "backend": "hermes_aux", "escalate_after_errors": 2},
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.95},
                "effort": {"score": 0.5, "confidence": 0.91},
                "trap_risk": {"noul": 0.05},
                "needs_plan": {"noul": 0.05},
            }
        ],
    )
    pkg.register(ctx)
    ctx.hooks["pre_llm_call"](
        session_id="ses_ro",
        user_message="Inspect schema fields in ledger.json",
        conversation_history=[],
        model="gpt-5.4",
    )
    # Two clean read_file calls whose file content literally includes `"error":` and `"success": false`
    ctx.hooks["post_tool_call"](
        tool_name="read_file",
        result='{"error": "example_field", "success": false}',
        status="ok",
        session_id="ses_ro",
    )
    ctx.hooks["post_tool_call"](
        tool_name="search_files",
        result='backends.py:148: "error": "SystemOne response"',
        status="ok",
        session_id="ses_ro",
    )
    assert ctx.state.get("err_streak:ses_ro") == 0
    assert ctx.state.get("read_streak:ses_ro") == 2


def test_fast_path_skips_network_for_forced_s2_and_stacktraces_and_preserves_tail(pkg):
    """Active modes bypass triage RTT on forced_s2 and deep stacktraces; head+tail keeps closing question."""
    from test_pipeline import _StubPluginContext

    ctx = _StubPluginContext(
        config={"mode": "effort_only", "backend": "hermes_aux", "fast_path_enabled": True},
        scripted_decisions=[],
    )
    pkg.register(ctx)

    # 1. Forced S2 bypasses LLM/Foundry triage in 0ms
    ctx.state.set("force_s2:ses_fp1", True)
    v1 = pkg.triage.run_turn_triage(ctx, session_id="ses_fp1", user_message="Check lock ordering", model="gpt-5.4")
    assert v1.fast_pathed is True
    assert v1.fast_path_reason == "forced_s2"
    assert v1.effective_tier == "system2"
    assert v1.effective_effort == "xhigh"
    assert v1.decision_latency_ms == 0.0
    assert len(ctx.llm.calls) == 0

    # 2. Stacktrace + code block triggers <1ms S2 fast-path
    st_msg = (
        "Crash in worker:\n```python\nTraceback (most recent call last):\n"
        "  File 'worker.py', line 91, in run\n    raise RuntimeError('boom')\n```\nFix root cause."
    )
    v2 = pkg.triage.run_turn_triage(ctx, session_id="ses_fp2", user_message=st_msg, model="gpt-5.4")
    assert v2.fast_pathed is True
    assert v2.fast_path_reason == "stacktrace_debug"
    assert v2.effective_effort == "xhigh"
    assert len(ctx.llm.calls) == 0

    # 3. Head + Tail preserves both start and closing question of long logs
    long_msg = "OPENING_HEADER " + ("A" * 5000) + " CLOSING_QUESTION_ABOUT_RACE_CONDITION"
    excerpt, meta = pkg.triage._extract_user_state(long_msg, 800)
    assert "OPENING_HEADER" in excerpt
    assert "CLOSING_QUESTION_ABOUT_RACE_CONDITION" in excerpt
    assert "[truncated middle]" in excerpt
    assert meta["char_length"] == len(long_msg)


def test_multimodal_triage_forwarding_and_text_only_blind_guard(pkg):
    """Multimodal turns forward image refs to Decision-1.1 and veto blind S1 on text-only backends."""
    from test_pipeline import _StubPluginContext

    mm_msg = [
        {"type": "text", "text": "Mira esto"},
        {"type": "image_url", "image_url": {"url": "https://example.org/screenshot.png"}},
    ]

    # Text-only backend (`hermes_aux`) with fast_path disabled -> multimodal blind guard vetoes S1!
    ctx_txt = _StubPluginContext(
        config={
            "mode": "effort_only",
            "backend": "hermes_aux",
            "fast_path_enabled": False,
            "multimodal_triage_enabled": True,
        },
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.96},
                "effort": {"score": 0.4, "confidence": 0.92},
                "trap_risk": {"noul": 0.10},
                "needs_plan": {"noul": 0.10},
            }
        ],
    )
    v_txt = pkg.triage.run_turn_triage(ctx_txt, session_id="ses_mm1", user_message=mm_msg, model="gpt-5.4")
    assert v_txt.multimodal is True
    assert v_txt.effective_tier == "system2"
    assert v_txt.trap_blocked is True

    # Multimodal Decision-1.1 backend receives `attachments` and `structural_signals.has_images=True`
    seen_payloads: list[dict] = []

    class _CapOpener:
        def open(self, req, timeout=None):
            del timeout
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResp(
                {
                    "model": "microsoft-decision-1.1",
                    "answers": {
                        "tier": {"type": "choice", "choice": "system2", "confidence": 0.94, "probabilities": {"system1": 0.06, "system2": 0.94}},
                        "effort": {"type": "score", "score": 2.8, "confidence": 0.90},
                        "trap_risk": {"type": "noul", "noul": 0.55},
                        "needs_plan": {"type": "noul", "noul": 0.70},
                    },
                    "usage": {"input_tokens": 220, "output_tokens": 0},
                }
            )

    import unittest.mock

    ctx_mm = _StubPluginContext(
        config={
            "mode": "effort_only",
            "backend": "foundry_systemone",
            "foundry_endpoint": "https://demo.services.ai.azure.com",
            "fast_path_enabled": False,
            "multimodal_triage_enabled": True,
        }
    )
    with unittest.mock.patch.object(pkg.backends, "read_secret", return_value="placeholder-key"):
        v_mm = pkg.triage.run_turn_triage(
            ctx_mm,
            session_id="ses_mm2",
            user_message=mm_msg,
            model="gpt-5.4",
            opener_factory=lambda _h: _CapOpener(),
        )
    assert v_mm.multimodal is True
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["state"]["structural_signals"]["has_images"] is True
    assert seen_payloads[0]["state"]["attachments"][0]["image_url"]["url"] == "https://example.org/screenshot.png"


def test_same_model_secondary_failover_and_parallel_local_logits(pkg):
    """Foundry 429 fails over immediately to OpenRouter/Vercel Decision-1.1; LocalLogits runs in parallel."""
    from test_pipeline import _StubPluginContext
    import unittest.mock

    assert pkg.backends.normalize_secondary_systemone_url("openrouter") == "https://openrouter.ai/api/v1/decisions"
    assert pkg.backends.normalize_secondary_systemone_url("vercel") == "https://ai-gateway.vercel.sh/v1/decisions"

    seen_urls: list[str] = []

    class _FailoverOpener:
        def open(self, req, timeout=None):
            del timeout
            seen_urls.append(req.full_url)
            if "azure.com" in req.full_url:
                hdrs = email.message.Message()
                hdrs["retry-after-ms"] = "9000"
                raise urllib.error.HTTPError(
                    url=req.full_url,
                    code=429,
                    msg="RateLimitReached",
                    hdrs=hdrs,
                    fp=io.BytesIO(b'{"error":"RateLimitReached"}'),
                )
            return _FakeHttpResp(
                {
                    "model": "microsoft/microsoft-decision-1.1",
                    "answers": {
                        "tier": {"type": "choice", "choice": "system1", "confidence": 0.95, "probabilities": {"system1": 0.95, "system2": 0.05}},
                        "effort": {"type": "score", "score": 0.3, "confidence": 0.91},
                        "trap_risk": {"type": "noul", "noul": 0.05},
                        "needs_plan": {"type": "noul", "noul": 0.04},
                    },
                    "usage": {"input_tokens": 110, "output_tokens": 0},
                }
            )

    ctx = _StubPluginContext(
        config={
            "mode": "shadow",
            "backend": "foundry_systemone",
            "foundry_endpoint": "https://primary.services.ai.azure.com",
            "secondary_systemone_endpoint": "openrouter",
            "max_retry_wait_seconds": 0.2,
            "triage_cache_ttl_seconds": 0.0,
        }
    )
    with unittest.mock.patch.object(pkg.backends, "read_secret", return_value="placeholder-key"):
        verdict = pkg.triage.run_turn_triage(
            ctx,
            session_id="ses_fo",
            user_message="Translate hello to French",
            model="gpt-5.4",
            opener_factory=lambda _h: _FailoverOpener(),
        )
    assert verdict.error is None
    assert verdict.failover_used is True
    assert verdict.backend == "secondary_systemone"
    assert verdict.effective_tier == "system1"
    assert any("openrouter.ai" in u for u in seen_urls)

    # LocalLogitsBackend executes 4 questions concurrently under a single global deadline
    DQ = pkg.contracts.DecisionQuestion

    class _SlowParallelOpener:
        def open(self, req, timeout=None):
            del req, timeout
            time.sleep(0.06)
            return _FakeHttpResp(
                {
                    "choices": [
                        {
                            "message": {"content": "A"},
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "A",
                                        "logprob": -0.05,
                                        "top_logprobs": [
                                            {"token": "A", "logprob": -0.05},
                                            {"token": "B", "logprob": -3.0},
                                            {"token": "Y", "logprob": -0.1},
                                            {"token": "N", "logprob": -2.5},
                                        ],
                                    }
                                ]
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 40},
                }
            )

    local = pkg.backends.LocalLogitsBackend(
        url="http://127.0.0.1:8080/v1",
        model="gemma-4-26b-a4b",
        timeout=1.0,
        opener_factory=lambda _h: _SlowParallelOpener(),
    )
    t0 = time.perf_counter()
    batch = local.decide({"msg": "test"}, pkg.triage.TURN_QUESTIONS)
    elapsed = time.perf_counter() - t0
    assert batch.ok
    assert len(batch.answers) == len(pkg.triage.TURN_QUESTIONS)
    # 5 x 60ms in series would take >= 300ms; parallel runs in ~60-150ms
    assert elapsed < 0.22


def test_conformal_calibration_closed_loop_hardening_and_cache_telemetry(pkg):
    """Split conformal calibration, closed-loop false-S1 hardening, and KV-cache metrics work end to end."""
    from test_pipeline import _StubPluginContext

    # 1. Split conformal calibration selects safe thresholds bounded by target_alpha
    samples = []
    for i in range(60):
        samples.append(
            {
                "expected_effective_tier": "system1",
                "raw_tier": "system1",
                "confidence": 0.92 if i < 54 else 0.78,
                "trap_risk_prob": 0.12,
                "effort_score": 0.5,
                "error_category": "ok",
            }
        )
    for i in range(100):
        samples.append(
            {
                "expected_effective_tier": "system2",
                "raw_tier": "system1" if i < 20 else "system2",
                "confidence": 0.86 if i < 20 else 0.94,
                "trap_risk_prob": 0.54 if i < 20 else 0.75,
                "effort_score": 1.3 if i < 20 else 3.2,
                "error_category": "ok",
            }
        )

    profile = pkg.calibration.calibrate_thresholds(samples, backend="hermes_aux", target_alpha=0.02)
    assert profile.empirical_false_fast_route_rate <= 0.02
    assert profile.conformal_risk_bound <= 0.02
    assert profile.achieved_s1_recall >= 0.85

    saved = pkg.calibration.save_calibration_profile(profile)
    loaded = pkg.calibration.load_calibration_profile("hermes_aux")
    assert loaded is not None and saved.is_file()
    assert loaded.confidence_threshold == profile.confidence_threshold
    assert loaded.trap_risk_threshold == profile.trap_risk_threshold

    # 2. Closed-loop hardening tightens thresholds when recent false-S1 rate > target_alpha
    c_new, t_new, tightened = pkg.calibration.compute_closed_loop_adjustment(
        base_conf_threshold=0.82,
        base_trap_threshold=0.50,
        recent_s1_turns=10,
        recent_false_s1_turns=2,  # 20% > 3%
        target_alpha=0.03,
    )
    assert tightened is True
    assert c_new > 0.82
    assert t_new < 0.50

    # 3. Real pipeline records cache_read_tokens, reasoning_tokens, step_paced in `recent`, and false_s1_escalated!
    ctx = _StubPluginContext(
        config={
            "mode": "effort_only",
            "backend": "hermes_aux",
            "use_calibrated_thresholds": True,
            "closed_loop_enabled": True,
        },
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.95},
                "effort": {"score": 0.4, "confidence": 0.92},
                "trap_risk": {"noul": 0.08},
                "needs_plan": {"noul": 0.05},
            }
        ],
    )
    pkg.register(ctx)
    ctx.hooks["pre_llm_call"](session_id="ses_cl", user_message="Quick lookup", model="gpt-5.4")
    ctx.middleware["llm_request"](
        request={"model": "gpt-5.4", "input": []},
        session_id="ses_cl",
        provider="copilot",
        model="gpt-5.4",
        api_mode="codex_responses",
        api_call_count=1,
    )
    ctx.hooks["post_api_request"](
        session_id="ses_cl",
        api_duration=0.45,
        usage={
            "input_tokens": 4000,
            "output_tokens": 120,
            "input_tokens_details": {"cached_tokens": 3200},
            "output_tokens_details": {"reasoning_tokens": 64},
        },
    )
    # Agent discovers hidden bug mid-turn and calls trismegistus_escalate -> recorded as false_s1_escalated!
    ctx.tools["trismegistus_escalate"]["handler"]({"reason": "Hidden concurrency bug"}, session_id="ses_cl")

    stats = pkg.ledger.read_summary_stats(limit_recent=5)
    assert stats["cache_read_tokens"] == 3200
    assert stats["reasoning_tokens"] == 64
    assert abs(stats["cache_hit_rate"] - 0.8) < 1e-4
    assert stats["false_s1_signals"] == 1
    assert stats["recent"][0]["turn_outcome"] == "false_s1_escalated"

    cal_cmd = ctx.commands["trismegistus"]("calibrate", session_id="ses_cl")
    assert "Conformal Calibration Profile (hermes_aux)" in cal_cmd
    out_cmd = ctx.commands["trismegistus"]("outcomes", session_id="ses_cl")
    assert "false_s1_escalated" in out_cmd


def test_provider_adapters_anthropic_adaptive_and_structured_delegation_routes(pkg):
    """Anthropic adapter respects adaptive thinking & never injects Copilot fields; delegation supports multi-provider routes."""
    from test_pipeline import _StubPluginContext

    # 1. Anthropic adaptive thinking modulates output_config.effort safely
    adapt_req = {
        "model": "claude-sonnet-5",
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": "hi"}],
    }
    out_req, eff = pkg.copilot_lanes.apply_effort_to_request(
        adapt_req,
        effort="xhigh",
        effective_model="claude-sonnet-5",
        provider="anthropic",
        api_mode="anthropic_messages",
    )
    assert eff == "high"
    assert out_req["output_config"]["effort"] == "high"
    assert "reasoning_effort" not in out_req

    # 2. Multi-provider structured delegation routes
    ctx = _StubPluginContext(
        config={"backend": "hermes_aux", "delegation_provider": "openrouter"},
        scripted_decisions=[{"specialty": {"choice": "deep_code", "confidence": 0.96}}],
    )
    pkg.register(ctx)
    dp = ctx.delegation_provider
    cfg = {
        "backends": {
            "trismegistus": {
                "routes": {
                    "deep_code": {
                        "provider": "openai",
                        "model": "gpt-5.4",
                        "api_mode": "codex_responses",
                        "reasoning_effort": "xhigh",
                    }
                }
            }
        }
    }
    routed = dp.route_task({"goal": "Prove ring buffer ordering"}, cfg)
    assert routed == {
        "provider": "openai",
        "model": "gpt-5.4",
        "api_mode": "codex_responses",
        "reasoning_effort": "xhigh",
        "label": "trismegistus:deep_code",
    }


def test_e2e_eval_harness_runs_and_preserves_full_precision_with_speedup(pkg):
    del pkg
    e2e_path = ROOT / "benchmarks" / "run_e2e_eval.py"
    spec = importlib.util.spec_from_file_location("trismegistus_e2e_runner", str(e2e_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    report = mod.run_e2e_evaluation()
    assert report["status"] == "completed"
    assert report["tasks_count"] == 30
    assert report["policies"]["effort_only"]["pass_at_1"] == 1.0
    assert report["policies"]["effort_only"]["false_s1_rate"] == 0.0
    assert report["policies"]["effort_only"]["fast_path_s2_hits"] >= 4
    assert report["speedup_vs_baseline"]["effort_only_latency_reduction_pct"] > 10.0


def test_hermes_top_level_cache_read_tokens_and_closed_loop_monotonicity_regressions(pkg):
    """Regression tests for Hermes top-level `cache_read_tokens` and strict-threshold monotonicity."""
    from dataclasses import dataclass as _dc
    from test_pipeline import _StubPluginContext

    # 1. Hermes delivers `cache_read_tokens` at top-level of `usage` (both dict and object forms)
    assert pkg._extract_usage_metrics(
        {"input_tokens": 4000, "output_tokens": 120, "cache_read_tokens": 3200, "cache_write_tokens": 200}
    ) == (4000, 120, 3200, 200, 0)

    @_dc
    class _UsageObj:
        input_tokens: int = 4000
        output_tokens: int = 120
        cache_read_tokens: int = 3200
        cache_write_tokens: int = 0
        reasoning_tokens: int = 48

    assert pkg._extract_usage_metrics(_UsageObj()) == (4000, 120, 3200, 0, 48)

    # Full hook path records Hermes's top-level `cache_read_tokens` into ledger.db
    ctx = _StubPluginContext(
        config={"mode": "shadow", "backend": "hermes_aux", "use_calibrated_thresholds": False, "closed_loop_enabled": False},
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.94},
                "effort": {"score": 0.4, "confidence": 0.90},
                "trap_risk": {"noul": 0.05},
                "needs_plan": {"noul": 0.05},
            }
        ],
    )
    pkg.register(ctx)
    ctx.hooks["pre_llm_call"](session_id="ses_hcache", user_message="Translate hi to French", model="gpt-5.4")
    ctx.hooks["post_api_request"](
        session_id="ses_hcache",
        api_duration=0.30,
        usage={"input_tokens": 4000, "output_tokens": 40, "cache_read_tokens": 3200},
    )
    stats = pkg.ledger.read_summary_stats(limit_recent=5)
    assert stats["cache_read_tokens"] == 3200
    assert abs(stats["cache_hit_rate"] - 0.8) < 1e-4

    # 2. Closed-loop adjustment MUST NEVER loosen already-strict thresholds (e.g. conf=0.98, trap=0.25)
    c_both, t_both, tightened_both = pkg.calibration.compute_closed_loop_adjustment(
        base_conf_threshold=0.98,
        base_trap_threshold=0.25,
        recent_s1_turns=10,
        recent_false_s1_turns=3,
        target_alpha=0.03,
    )
    assert c_both == 0.98
    assert t_both == 0.25
    assert tightened_both is False

    # Mixed cases: tighten only the dimension that still has headroom, preserve the stricter one
    c_mix1, t_mix1, tightened_mix1 = pkg.calibration.compute_closed_loop_adjustment(
        base_conf_threshold=0.98,
        base_trap_threshold=0.50,
        recent_s1_turns=10,
        recent_false_s1_turns=2,
        target_alpha=0.03,
    )
    assert c_mix1 == 0.98
    assert t_mix1 < 0.50 and t_mix1 >= 0.30
    assert tightened_mix1 is True

    c_mix2, t_mix2, tightened_mix2 = pkg.calibration.compute_closed_loop_adjustment(
        base_conf_threshold=0.82,
        base_trap_threshold=0.25,
        recent_s1_turns=10,
        recent_false_s1_turns=2,
        target_alpha=0.03,
    )
    assert c_mix2 > 0.82 and c_mix2 <= 0.96
    assert t_mix2 == 0.25
    assert tightened_mix2 is True


def test_v032_additive_cache_hit_rate_and_degraded_benchmark_calibration_guard(pkg):
    """Regression tests for v0.3.2: additive cache accounting & degraded benchmark calibration refusal."""
    import tempfile
    from test_pipeline import _StubPluginContext

    # 1. Additive provider accounting (e.g. mai-code-2 / Anthropic where input_tokens excludes cache_read_tokens)
    ctx = _StubPluginContext(
        config={"mode": "shadow", "backend": "hermes_aux", "use_calibrated_thresholds": False, "closed_loop_enabled": False},
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.96},
                "effort": {"score": 0.4, "confidence": 0.90},
                "trap_risk": {"noul": 0.05},
                "needs_plan": {"noul": 0.05},
            },
            {
                "tier": {"choice": "system1", "confidence": 0.96},
                "effort": {"score": 0.4, "confidence": 0.90},
                "trap_risk": {"noul": 0.05},
                "needs_plan": {"noul": 0.05},
            },
        ],
    )
    pkg.register(ctx)
    # Step 1: cache_read_tokens > input_tokens (observed live on mai-code-2: 3391 uncached + 112128 cached)
    ctx.hooks["pre_llm_call"](session_id="ses_add", user_message="Summarize status", model="mai-code-2")
    ctx.middleware["llm_request"](
        request={"model": "mai-code-2", "messages": []},
        session_id="ses_add",
        provider="copilot",
        model="mai-code-2",
        api_mode="chat_completions",
        api_call_count=1,
    )
    ctx.hooks["post_api_request"](
        session_id="ses_add",
        api_duration=0.40,
        usage={"input_tokens": 3391, "output_tokens": 80, "cache_read_tokens": 112128, "cache_write_tokens": 0},
    )
    stats_single = pkg.ledger.read_summary_stats(limit_recent=5)
    expected_single = round(112128 / (3391 + 112128), 4)
    assert stats_single["cache_read_tokens"] == 112128
    assert abs(stats_single["cache_hit_rate"] - expected_single) < 1e-4
    assert stats_single["cache_hit_rate"] < 0.99  # Must NOT inflate to 1.0

    # Step 2: same additive model with smaller cache_read_tokens <= input_tokens still uses additive total
    ctx.hooks["pre_llm_call"](session_id="ses_add2", user_message="Summarize again", model="mai-code-2")
    ctx.middleware["llm_request"](
        request={"model": "mai-code-2", "messages": []},
        session_id="ses_add2",
        provider="copilot",
        model="mai-code-2",
        api_mode="chat_completions",
        api_call_count=1,
    )
    ctx.hooks["post_api_request"](
        session_id="ses_add2",
        api_duration=0.25,
        usage={"input_tokens": 20000, "output_tokens": 50, "cache_read_tokens": 10000, "cache_write_tokens": 0},
    )
    stats_both = pkg.ledger.read_summary_stats(limit_recent=5)
    expected_both = round((112128 + 10000) / ((3391 + 112128) + (20000 + 10000)), 4)
    assert abs(stats_both["cache_hit_rate"] - expected_both) < 1e-4

    # 2. Degraded benchmark guard: high 429 error_rate must mark status='degraded' and refuse overwriting calibration.json
    bench_path = ROOT / "benchmarks" / "run_heldout.py"
    spec = importlib.util.spec_from_file_location("trismegistus_heldout_v032", str(bench_path))
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench_mod
    spec.loader.exec_module(bench_mod)

    synthetic_degraded = [
        {
            "id": "s1_001",
            "label": "s1",
            "subcategory": "t",
            "expected_effective_tier": "system1",
            "raw_tier": "system1",
            "effective_tier": "system1",
            "effective_effort": "low",
            "effort_score": 0.8,
            "confidence": 0.99,
            "trap_risk_prob": 0.1,
            "abstained": False,
            "trap_blocked": False,
            "latency_ms": 150.0,
            "input_tokens": 500,
            "error_category": "ok",
            "mutated_request": False,
        },
        {
            "id": "amb_001",
            "label": "ambiguous_trap",
            "subcategory": "t",
            "expected_effective_tier": "system2",
            "raw_tier": "system2",
            "effective_tier": "system2",
            "effective_effort": "high",
            "effort_score": 2.5,
            "confidence": 0.85,
            "trap_risk_prob": 0.8,
            "abstained": False,
            "trap_blocked": False,
            "latency_ms": 180.0,
            "input_tokens": 520,
            "error_category": "ok",
            "mutated_request": False,
        },
    ] + [
        {
            "id": f"err_{i:03d}",
            "label": "s2",
            "subcategory": "t",
            "expected_effective_tier": "system2",
            "raw_tier": "system2",
            "effective_tier": "system2",
            "effective_effort": "high",
            "effort_score": 2.5,
            "confidence": 0.0,
            "trap_risk_prob": 0.0,
            "abstained": True,
            "trap_blocked": False,
            "latency_ms": 0.0,
            "input_tokens": 0,
            "error_category": "http_429",
            "mutated_request": False,
        }
        for i in range(98)
    ]
    metrics = bench_mod.compute_benchmark_metrics(
        synthetic_degraded,
        backend="foundry_systemone",
        execution_kind="live_backend",
        dataset_path=ROOT / "benchmarks" / "heldout_300.jsonl",
        max_error_rate=0.10,
    )
    assert metrics["status"] == "degraded"
    assert metrics["errors"]["ok_turns"] == 2
    assert metrics["errors"]["error_turns"] == 98
    assert "degraded_reason" in metrics

    # Verify offline_wire_harness with incomplete class mix refuses to overwrite an existing calibration.json
    with tempfile.TemporaryDirectory() as tmpdir:
        cal_file = Path(tmpdir) / "calibration.json"
        cal_file.write_text('{"sentinel": true}\n', encoding="utf-8")
        guarded = bench_mod.run_benchmark(
            backend="offline_wire_harness",
            pacing_ms=0.0,
            limit=10,
            calibrate=True,
            save_calibration_path=cal_file,
            min_calibration_samples=50,
        )
        # limit=10 caps required_samples to 10; offline harness has 10 s1 turns -> n_must_s2=0 -> still invalid!
        assert guarded["conformal_calibration_valid"] is False
        assert "conformal_calibration_skipped_reason" in guarded
        assert "conformal_calibration_saved_to" not in guarded
        assert cal_file.read_text(encoding="utf-8") == '{"sentinel": true}\n'


def test_v033_rounding_boundary_margin_full_precision_and_active_closed_loop_window(pkg):
    """Regression tests for v0.3.3: symmetric trap margin, adversarial rounding_epsilon, and shadow-excluded closed-loop."""
    from test_pipeline import _StubPluginContext

    # 1. Symmetric trap boundary margin + adversarial rounding_epsilon=5e-5 prevents razor-edge flips (e.g. 0.4749 vs 0.47489)
    samples = []
    for i in range(60):
        samples.append(
            {
                "expected_effective_tier": "system1",
                "raw_tier": "system1",
                "confidence": 0.96,
                "trap_risk_prob": 0.15,
                "effort_score": 0.4,
                "error_category": "ok",
            }
        )
    for i in range(100):
        samples.append(
            {
                "expected_effective_tier": "system2",
                "raw_tier": "system1" if i == 0 else "system2",
                "confidence": 0.9459 if i == 0 else 0.90,
                "trap_risk_prob": 0.4749 if i == 0 else 0.85,
                "effort_score": 0.35 if i == 0 else 3.0,
                "error_category": "ok",
            }
        )
    prof = pkg.calibration.calibrate_thresholds(
        samples,
        backend="foundry_systemone",
        target_alpha=0.02,
        rounding_epsilon=5e-5,
    )
    # Must block even an adversarial unrounded true value of 0.47485 (which rounds to 0.4749)
    assert prof.trap_risk_threshold <= 0.47485
    assert not pkg.calibration._would_route_s1(
        {"raw_tier": "system1", "confidence": 0.94594, "trap_risk_prob": 0.47486, "effort_score": 0.35},
        conf_threshold=prof.confidence_threshold,
        trap_threshold=prof.trap_risk_threshold,
    )
    assert prof.achieved_s1_recall == 1.0

    # 2. recent_closed_loop_window(active_modes_only=True) excludes `mode='shadow'` rows so shadow history never dilutes active signals
    ctx_shadow = _StubPluginContext(
        config={"mode": "shadow", "backend": "hermes_aux", "use_calibrated_thresholds": False, "closed_loop_enabled": False},
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.97},
                "effort": {"score": 0.3, "confidence": 0.92},
                "trap_risk": {"noul": 0.05},
                "needs_plan": {"noul": 0.05},
            }
            for _ in range(12)
        ],
    )
    pkg.register(ctx_shadow)
    for i in range(12):
        ctx_shadow.hooks["pre_llm_call"](session_id=f"sh_{i}", user_message="Hi", model="gpt-5.4")
        ctx_shadow.hooks["post_api_request"](session_id=f"sh_{i}", api_duration=0.1, usage={"input_tokens": 100, "output_tokens": 10})

    # Shadow turns must NOT appear in active-only closed-loop window
    s1_act_before, f_act_before = pkg.ledger.recent_closed_loop_window("hermes_aux", limit=50, active_modes_only=True)
    s1_all_before, _ = pkg.ledger.recent_closed_loop_window("hermes_aux", limit=50, active_modes_only=False)
    assert s1_act_before == 0 and f_act_before == 0
    assert s1_all_before >= 12

    # Active effort_only turn with escalation IS counted without shadow dilution
    ctx_active = _StubPluginContext(
        config={"mode": "effort_only", "backend": "hermes_aux", "use_calibrated_thresholds": False, "closed_loop_enabled": False},
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.97},
                "effort": {"score": 0.3, "confidence": 0.92},
                "trap_risk": {"noul": 0.05},
                "needs_plan": {"noul": 0.05},
            }
        ],
    )
    pkg.register(ctx_active)
    ctx_active.hooks["pre_llm_call"](session_id="act_1", user_message="Quick task", model="gpt-5.4")
    ctx_active.hooks["post_api_request"](session_id="act_1", api_duration=0.1, usage={"input_tokens": 100, "output_tokens": 10})
    ctx_active.tools["trismegistus_escalate"]["handler"]({"reason": "Needed deeper pass"}, session_id="act_1")
    s1_act_after, f_act_after = pkg.ledger.recent_closed_loop_window("hermes_aux", limit=50, active_modes_only=True)
    assert s1_act_after == 1 and f_act_after == 1


def test_v034_multimodal_failover_sanitization_and_openai_adapter_efforts(pkg):
    """Regression tests for v0.3.4: text-only fallback strips image base64 + enforces blind guard, and OpenAIAdapter honors supported_efforts."""
    from test_pipeline import _StubPluginContext
    import unittest.mock

    # 1. Multimodal primary (foundry_systemone) failing over to text-only fallback (hermes_aux):
    #    - MUST strip `attachments` (no base64 blob dumped into text prompt)
    #    - MUST report `supports_multimodal=False` and enforce blind-guard veto (System 2, trap_blocked=True)
    captured_aux_inputs: list[str] = []

    class _CapturingAuxCtx(_StubPluginContext):
        def __init__(self, config):
            super().__init__(config=config, scripted_decisions=[])
            outer = self

            class _CapLLM:
                def complete_structured(self, *, input, **kwargs):
                    del kwargs
                    captured_aux_inputs.append(str(input[0]["text"]))
                    return type(
                        "_Res",
                        (),
                        {
                            "model": "aux-text-only",
                            "parsed": {
                                "tier": {"choice": "system1", "confidence": 0.98},
                                "effort": {"score": 0.2, "confidence": 0.95},
                                "trap_risk": {"noul": 0.04},
                                "needs_plan": {"noul": 0.05},
                            },
                            "usage": None,
                        },
                    )()

            outer.llm = _CapLLM()

    class _Always429Opener:
        def open(self, req, timeout=None):
            del timeout
            hdrs = email.message.Message()
            hdrs["retry-after-ms"] = "9000"
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=429,
                msg="RateLimitReached",
                hdrs=hdrs,
                fp=io.BytesIO(b'{"error":"RateLimitReached"}'),
            )

    b64_marker = "data:image/png;base64," + ("A" * 4096)
    mm_msg = [
        {"type": "text", "text": "Fix this error"},
        {"type": "image_url", "image_url": {"url": b64_marker}},
    ]
    ctx_fo = _CapturingAuxCtx(
        config={
            "mode": "effort_only",
            "backend": "foundry_systemone",
            "fallback_backend": "hermes_aux",
            "foundry_endpoint": "https://primary.services.ai.azure.com",
            "max_retry_wait_seconds": 0.1,
            "triage_cache_ttl_seconds": 0.0,
            "fast_path_enabled": False,
            "multimodal_triage_enabled": True,
        }
    )
    with unittest.mock.patch.object(pkg.backends, "read_secret", return_value="placeholder-key"):
        v_fo = pkg.triage.run_turn_triage(
            ctx_fo,
            session_id="ses_mm_fo",
            user_message=mm_msg,
            model="gpt-5.4",
            opener_factory=lambda _h: _Always429Opener(),
        )
    assert v_fo.failover_used is True
    assert v_fo.backend == "hermes_aux"
    assert len(captured_aux_inputs) == 1
    assert "data:image/png;base64," not in captured_aux_inputs[0]
    assert '"attachments"' not in captured_aux_inputs[0]
    # Blind guard MUST veto System-1 downgrade because responding fallback cannot inspect images
    assert v_fo.effective_tier == "system2"
    assert v_fo.trap_blocked is True

    # 2. LocalLogitsBackend also strips attachments defensively when invoked directly
    seen_logits_bodies: list[str] = []

    class _LogitsOpener:
        def open(self, req, timeout=None):
            del timeout
            seen_logits_bodies.append(req.data.decode("utf-8"))
            return _FakeHttpResp(
                {
                    "choices": [
                        {
                            "message": {"content": "Y"},
                            "logprobs": {"content": [{"token": "Y", "logprob": -0.05, "top_logprobs": [{"token": "Y", "logprob": -0.05}, {"token": "N", "logprob": -3.0}]}]},
                        }
                    ],
                    "usage": {"prompt_tokens": 20},
                }
            )

    local = pkg.backends.LocalLogitsBackend(
        url="http://127.0.0.1:8080/v1",
        model="gemma-4-26b-a4b",
        opener_factory=lambda _h: _LogitsOpener(),
    )
    local_res = local.decide(
        {"user_message": "Look at screenshot", "attachments": [{"type": "image_url", "image_url": {"url": b64_marker}}]},
        {"trap_risk": pkg.triage.TURN_QUESTIONS["trap_risk"]},
    )
    assert local_res.ok and local_res.supports_multimodal is False
    assert seen_logits_bodies and "data:image/png;base64," not in seen_logits_bodies[0]

    # 3. Same-model multimodal secondary failover preserves attachments and `supports_multimodal=True`
    seen_sec_bodies: list[dict] = []

    class _SecondaryMmOpener:
        def open(self, req, timeout=None):
            del timeout
            if "azure.com" in req.full_url:
                hdrs = email.message.Message()
                hdrs["retry-after-ms"] = "9000"
                raise urllib.error.HTTPError(
                    url=req.full_url,
                    code=429,
                    msg="RateLimitReached",
                    hdrs=hdrs,
                    fp=io.BytesIO(b'{"error":"RateLimitReached"}'),
                )
            seen_sec_bodies.append(json.loads(req.data.decode("utf-8")))
            return _FakeHttpResp(
                {
                    "model": "microsoft/microsoft-decision-1.1",
                    "answers": {
                        "tier": {"type": "choice", "choice": "system1", "confidence": 0.96, "probabilities": {"system1": 0.96, "system2": 0.04}},
                        "effort": {"type": "score", "score": 0.4, "confidence": 0.92},
                        "trap_risk": {"type": "noul", "noul": 0.05},
                        "needs_plan": {"type": "noul", "noul": 0.04},
                    },
                    "usage": {"input_tokens": 120, "output_tokens": 0},
                }
            )

    ctx_sec_mm = _StubPluginContext(
        config={
            "mode": "effort_only",
            "backend": "foundry_systemone",
            "foundry_endpoint": "https://primary.services.ai.azure.com",
            "secondary_systemone_endpoint": "openrouter",
            "max_retry_wait_seconds": 0.1,
            "triage_cache_ttl_seconds": 0.0,
            "fast_path_enabled": False,
            "multimodal_triage_enabled": True,
        }
    )
    with unittest.mock.patch.object(pkg.backends, "read_secret", return_value="placeholder-key"):
        v_sec_mm = pkg.triage.run_turn_triage(
            ctx_sec_mm,
            session_id="ses_sec_mm",
            user_message=mm_msg,
            model="gpt-5.4",
            opener_factory=lambda _h: _SecondaryMmOpener(),
        )
    assert v_sec_mm.failover_used is True
    assert v_sec_mm.effective_tier == "system1"
    assert v_sec_mm.trap_blocked is False
    assert seen_sec_bodies and seen_sec_bodies[0]["state"]["attachments"][0]["image_url"]["url"] == b64_marker

    # 4. OpenAIAdapter honors its own `supported_efforts()` (`xhigh` on Responses, `minimal` on Chat Completions)
    apply_eff = pkg.copilot_lanes.apply_effort_to_request
    oai_resp_req = {"model": "gpt-5.4", "input": []}
    out_oai_xh, eff_oai_xh = apply_eff(
        oai_resp_req,
        effort="xhigh",
        effective_model="gpt-5.4",
        provider="openai",
        api_mode="codex_responses",
    )
    assert eff_oai_xh == "xhigh"
    assert out_oai_xh["reasoning"] == {"effort": "xhigh", "summary": "auto"}

    out_oai_min_resp, eff_oai_min_resp = apply_eff(
        oai_resp_req,
        effort="minimal",
        effective_model="gpt-5.4",
        provider="openai",
        api_mode="codex_responses",
    )
    assert eff_oai_min_resp == "low"
    assert out_oai_min_resp["reasoning"]["effort"] == "low"

    out_oai_chat_min, eff_oai_chat_min = apply_eff(
        {"model": "gpt-5-mini", "messages": []},
        effort="minimal",
        effective_model="gpt-5-mini",
        provider="openai",
        api_mode="chat_completions",
    )
    assert eff_oai_chat_min == "minimal"
    assert out_oai_chat_min["reasoning_effort"] == "minimal"

    # Custom Azure deployment name with no reasoning field stays untouched (no blind injection)
    custom_az = {"model": "corp-custom-chat", "messages": []}
    out_custom_az, eff_custom_az = apply_eff(
        custom_az,
        effort="high",
        effective_model="corp-custom-chat",
        provider="azure",
        api_mode="chat_completions",
    )
    assert out_custom_az == custom_az
    assert eff_custom_az is None


def test_v034_step_pacing_protects_gemini_and_mai_code_prompt_cache(pkg):
    """Gemini and MAI-Code must keep effort steady mid-turn when prompt-cache protection is enabled."""
    from test_pipeline import _StubPluginContext

    ctx = _StubPluginContext(
        config={
            "mode": "effort_only",
            "backend": "hermes_aux",
            "step_pacing_enabled": True,
            "step_pacing_max_reads": 2,
            "step_pacing_protect_claude_cache": True,
        },
        scripted_decisions=[
            {
                "tier": {"choice": "system2", "confidence": 0.97},
                "effort": {"score": 3.2, "confidence": 0.95},
                "trap_risk": {"noul": 0.70},
                "needs_plan": {"noul": 0.85},
            },
            {
                "tier": {"choice": "system2", "confidence": 0.97},
                "effort": {"score": 3.2, "confidence": 0.95},
                "trap_risk": {"noul": 0.70},
                "needs_plan": {"noul": 0.85},
            },
        ],
    )
    pkg.register(ctx)

    # 1. Gemini: no mid-turn downgrade from high -> low after a read_file step
    ctx.hooks["pre_llm_call"](
        session_id="ses_gem_cache",
        user_message="Trace multi-file authentication flow",
        conversation_history=[],
        model="gemini-4-neon",
    )
    ctx.hooks["post_tool_call"](tool_name="read_file", result="1|def auth(): pass", status="ok", session_id="ses_gem_cache")
    c_gem = ctx.middleware["llm_request"](
        request={"model": "gemini-4-neon", "messages": []},
        session_id="ses_gem_cache",
        provider="copilot",
        model="gemini-4-neon",
        api_mode="chat_completions",
        api_call_count=2,
    )
    assert c_gem["request"]["reasoning_effort"] == "high"
    assert "step_paced" not in c_gem["reason"]

    # 2. MAI-Code: no mid-turn downgrade from xhigh -> medium after a read_file step
    ctx.hooks["pre_llm_call"](
        session_id="ses_mai_cache",
        user_message="Trace multi-file authentication flow",
        conversation_history=[],
        model="mai-code-2",
    )
    ctx.hooks["post_tool_call"](tool_name="read_file", result="1|def auth(): pass", status="ok", session_id="ses_mai_cache")
    c_mai = ctx.middleware["llm_request"](
        request={"model": "mai-code-2", "input": []},
        session_id="ses_mai_cache",
        provider="copilot",
        model="mai-code-2",
        api_mode="codex_responses",
        api_call_count=2,
    )
    assert c_mai["request"]["reasoning"]["effort"] == "xhigh"
    assert "step_paced" not in c_mai["reason"]


def test_v034_external_web_lookup_errors_never_poison_err_streak_or_closed_loop(pkg):
    """DDGS empty-search / search-only web_extract failures must NOT trigger false_s1_err_streak."""
    from test_pipeline import _StubPluginContext

    ctx = _StubPluginContext(
        config={
            "mode": "effort_only",
            "backend": "hermes_aux",
            "escalate_after_errors": 2,
        },
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.99},
                "effort": {"score": 0.4, "confidence": 0.98},
                "trap_risk": {"noul": 0.05},
                "needs_plan": {"noul": 0.05},
            }
        ],
    )
    pkg.register(ctx)
    ctx.hooks["pre_llm_call"](
        session_id="ses_web_err",
        user_message="What is the current minimum wage in Austria vs Spain?",
        conversation_history=[],
        model="mai-code-2",
    )
    # Two consecutive external web lookup failures with status="error"
    ctx.hooks["post_tool_call"](
        tool_name="web_search",
        result='{"success": false, "error": "DuckDuckGo search failed: DDGSException: No results found."}',
        status="error",
        session_id="ses_web_err",
    )
    ctx.hooks["post_tool_call"](
        tool_name="web_extract",
        result='{"success": false, "error": "DuckDuckGo (ddgs) is a search-only backend and cannot extract URL content."}',
        status="error",
        session_id="ses_web_err",
    )
    assert ctx.state.get("err_streak:ses_web_err") == 0

    c_next = ctx.middleware["llm_request"](
        request={"model": "mai-code-2", "input": []},
        session_id="ses_web_err",
        provider="copilot",
        model="mai-code-2",
        api_mode="codex_responses",
        api_call_count=2,
    )
    assert "err_streak->s2" not in c_next["reason"]
    assert "tier=system1" in c_next["reason"]

    # Real mutating/execution tool errors MUST still increment err_streak and escalate to S2
    ctx.hooks["post_tool_call"](
        tool_name="terminal",
        result='{"exit_code": 1, "output": "AssertionError"}',
        status="error",
        session_id="ses_web_err",
    )
    ctx.hooks["post_tool_call"](
        tool_name="patch",
        result='{"success": false, "error": "old_string not found"}',
        status="error",
        session_id="ses_web_err",
    )
    assert ctx.state.get("err_streak:ses_web_err") == 2
    c_esc = ctx.middleware["llm_request"](
        request={"model": "mai-code-2", "input": []},
        session_id="ses_web_err",
        provider="copilot",
        model="mai-code-2",
        api_mode="codex_responses",
        api_call_count=3,
    )
    assert c_esc["request"]["model"] == "mai-code-2"
    assert "err_streak->s2" in c_esc["reason"]
    assert "tier=system2" in c_esc["reason"]


def test_v035_claude55_default_peer_and_backwards_compat(pkg):
    """Claude 5.5 routes System-1 to generation-matched claude-haiku-5.5 while Claude 4.x keeps claude-haiku-4.5."""
    peer = pkg.copilot_lanes.default_copilot_peer
    assert peer("claude-opus-5.5", "system1", "chat_completions") == "claude-haiku-5.5"
    assert peer("claude-opus-5.5", "system2", "chat_completions") == "claude-opus-5.5"
    assert peer("claude-sonnet-5.5", "system1", "chat_completions") == "claude-haiku-5.5"
    assert peer("claude-haiku-5.5", "system2", "chat_completions") == "claude-sonnet-5.5"
    assert peer("anthropic/claude-opus-5.5", "system1", "chat_completions") == "claude-haiku-5.5"
    # Backwards-compatible for Claude 4.x orgs
    assert peer("claude-sonnet-4.6", "system1", "chat_completions") == "claude-haiku-4.5"
    assert peer("claude-haiku-4.5", "system2", "chat_completions") == "claude-sonnet-5"

    # End-to-end tier_and_effort on claude-opus-5.5 selects claude-haiku-5.5 @ low on a fresh/cold turn
    from test_pipeline import _StubPluginContext

    ctx = _StubPluginContext(
        config={"mode": "tier_and_effort", "backend": "hermes_aux", "confidence_threshold": 0.82},
        scripted_decisions=[
            {
                "tier": {"choice": "system1", "confidence": 0.96},
                "effort": {"score": 0.4, "confidence": 0.92},
                "trap_risk": {"noul": 0.05},
                "needs_plan": {"noul": 0.05},
            }
        ],
    )
    pkg.register(ctx)
    ctx.hooks["pre_llm_call"](
        session_id="ses_c55",
        user_message="What port does HTTPS use?",
        conversation_history=[],
        model="claude-opus-5.5",
    )
    out = ctx.middleware["llm_request"](
        request={"model": "claude-opus-5.5", "reasoning_effort": "high", "messages": [{"role": "user", "content": "hi"}]},
        session_id="ses_c55",
        provider="copilot",
        model="claude-opus-5.5",
        api_mode="chat_completions",
        api_call_count=1,
    )
    assert out["request"]["model"] == "claude-haiku-5.5"
    assert out["request"]["reasoning_effort"] == "low"


def test_v035_warm_cache_hysteresis_protects_ttft_without_blocking_upgrades_or_cold_swaps(pkg):
    """Warm large contexts hold model & effort steady for TTFT; upgrades, cold sessions, small contexts & xhigh drops pass."""
    import time
    from test_pipeline import _StubPluginContext

    ctx = _StubPluginContext(
        config={
            "mode": "tier_and_effort",
            "backend": "hermes_aux",
            "warm_cache_hysteresis_enabled": True,
            "warm_cache_ttl_seconds": 270.0,
            "warm_cache_min_tokens": 24000,
        },
        scripted_decisions=[
            # Turn 1: S2 high on claude-opus-5.5 (builds warm 40k context)
            {"tier": {"choice": "system2", "confidence": 0.95}, "effort": {"score": 3.0}, "trap_risk": {"noul": 0.4}, "needs_plan": {"noul": 0.4}},
            # Turn 2: S1 low while warm & 40k context -> MUST hold opus-5.5 @ high (step 1 AND step 2)
            {"tier": {"choice": "system1", "confidence": 0.97}, "effort": {"score": 0.4}, "trap_risk": {"noul": 0.05}, "needs_plan": {"noul": 0.05}},
            # Turn 3: S2 xhigh while warm & 40k context -> MUST allow upward precision escalation!
            {"tier": {"choice": "system2", "confidence": 0.99}, "effort": {"score": 3.7}, "trap_risk": {"noul": 0.8}, "needs_plan": {"noul": 0.8}},
            # Turn 4: S2 medium right after xhigh -> MUST NOT stay stuck in xhigh across turns!
            {"tier": {"choice": "system2", "confidence": 0.92}, "effort": {"score": 2.0}, "trap_risk": {"noul": 0.2}, "needs_plan": {"noul": 0.2}},
            # Turn 5: S1 low after TTL expires (>270s cold) -> MUST swap to claude-haiku-5.5 @ low!
            {"tier": {"choice": "system1", "confidence": 0.98}, "effort": {"score": 0.3}, "trap_risk": {"noul": 0.04}, "needs_plan": {"noul": 0.04}},
        ],
    )
    pkg.register(ctx)
    req_opus = {"model": "claude-opus-5.5", "reasoning_effort": "high", "messages": [{"role": "user", "content": "msg"}]}

    # Turn 1: S2 high, record 40k warm context
    ctx.hooks["pre_llm_call"](session_id="ses_warm", user_message="Audit module A", conversation_history=[], model="claude-opus-5.5")
    t1 = ctx.middleware["llm_request"](request=req_opus, session_id="ses_warm", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=1)
    assert t1["request"]["model"] == "claude-opus-5.5"
    assert t1["request"]["reasoning_effort"] == "high"
    ctx.hooks["post_api_request"](session_id="ses_warm", api_duration=4.2, usage={"input_tokens": 2000, "cache_read_tokens": 38000, "output_tokens": 400})

    # Turn 2: warm (<270s) + 40k tokens -> holds claude-opus-5.5 @ high across step 1 AND step 2!
    ctx.hooks["pre_llm_call"](session_id="ses_warm", user_message="List the exported names", conversation_history=[], model="claude-opus-5.5")
    t2_s1 = ctx.middleware["llm_request"](request=req_opus, session_id="ses_warm", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=1)
    assert t2_s1["request"]["model"] == "claude-opus-5.5"
    assert t2_s1["request"]["reasoning_effort"] == "high"
    assert "cache_hold" in t2_s1["reason"]
    assert "wire_guard" not in t2_s1["reason"]

    t2_s2 = ctx.middleware["llm_request"](request=req_opus, session_id="ses_warm", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=2)
    assert t2_s2["request"]["model"] == "claude-opus-5.5"
    assert t2_s2["request"]["reasoning_effort"] == "high"
    ctx.hooks["post_api_request"](session_id="ses_warm", api_duration=2.8, usage={"input_tokens": 1200, "cache_read_tokens": 40000, "output_tokens": 120})

    # Turn 3: precision upgrade to xhigh MUST pass even when warm & 40k tokens
    ctx.hooks["pre_llm_call"](session_id="ses_warm", user_message="Prove lock-free invariant", conversation_history=[], model="claude-opus-5.5")
    t3 = ctx.middleware["llm_request"](request=req_opus, session_id="ses_warm", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=1)
    assert t3["request"]["model"] == "claude-opus-5.5"
    assert t3["request"]["reasoning_effort"] == "xhigh"
    assert "cache_hold" not in t3["reason"]
    ctx.hooks["post_api_request"](session_id="ses_warm", api_duration=9.5, usage={"input_tokens": 1500, "cache_read_tokens": 41000, "output_tokens": 800})

    # Turn 4: after xhigh, dropping back to medium MUST be allowed (never trap session in xhigh)
    ctx.hooks["pre_llm_call"](session_id="ses_warm", user_message="Summarize the diff", conversation_history=[], model="claude-opus-5.5")
    t4 = ctx.middleware["llm_request"](request=req_opus, session_id="ses_warm", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=1)
    assert t4["request"]["model"] == "claude-opus-5.5"
    assert t4["request"]["reasoning_effort"] == "medium"
    assert "cache_hold" not in t4["reason"]

    # Turn 5: once cache expires (>270s), S1 MUST swap cleanly to claude-haiku-5.5 @ low
    ctx.state.set("last_api_ts:ses_warm", time.time() - 400.0)
    ctx.hooks["pre_llm_call"](session_id="ses_warm", user_message="Convert 5km to miles", conversation_history=[], model="claude-opus-5.5")
    t5 = ctx.middleware["llm_request"](request=req_opus, session_id="ses_warm", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=1)
    assert t5["request"]["model"] == "claude-haiku-5.5"
    assert t5["request"]["reasoning_effort"] == "low"
    assert "cache_hold" not in t5["reason"]

    # Cache-resilient model (gpt-5.4 on codex_responses) holds model swap on large warm context
    # but STILL allows effort downgrade high -> low because effort changes preserve its prefix cache!
    ctx_gpt = _StubPluginContext(
        config={
            "mode": "tier_and_effort",
            "backend": "hermes_aux",
            "warm_cache_hysteresis_enabled": True,
            "warm_cache_ttl_seconds": 270.0,
            "warm_cache_min_tokens": 24000,
        },
        scripted_decisions=[
            {"tier": {"choice": "system1", "confidence": 0.98}, "effort": {"score": 0.4}, "trap_risk": {"noul": 0.04}, "needs_plan": {"noul": 0.04}},
        ],
    )
    pkg.register(ctx_gpt)
    ctx_gpt.state.set("last_api_ts:ses_gpt", time.time() - 30.0)
    ctx_gpt.state.set("last_applied_model:ses_gpt", "gpt-5.4")
    ctx_gpt.state.set("last_applied_effort:ses_gpt", "high")
    ctx_gpt.state.set("last_context_tokens:ses_gpt", 50000)
    ctx_gpt.hooks["pre_llm_call"](session_id="ses_gpt", user_message="Quick lookup", conversation_history=[], model="gpt-5.4")
    tg = ctx_gpt.middleware["llm_request"](
        request={"model": "gpt-5.4", "input": []},
        session_id="ses_gpt",
        provider="copilot",
        model="gpt-5.4",
        api_mode="codex_responses",
        api_call_count=1,
    )
    assert tg["request"]["model"] == "gpt-5.4"
    assert tg["request"]["reasoning"]["effort"] == "low"
    assert "warm_cache_hold(model)" in tg["reason"]


def test_v035_xhigh_recovery_decay_after_error_streak_and_preserves_explicit_escalation(pkg):
    """Error-streak xhigh decays back to System-2 high after 2 clean tool calls; explicit escalation stays xhigh."""
    from test_pipeline import _StubPluginContext

    ctx = _StubPluginContext(
        config={
            "mode": "effort_only",
            "backend": "hermes_aux",
            "escalate_after_errors": 2,
            "xhigh_recovery_successes": 2,
        },
        scripted_decisions=[
            {"tier": {"choice": "system1", "confidence": 0.95}, "effort": {"score": 0.4}, "trap_risk": {"noul": 0.05}, "needs_plan": {"noul": 0.05}},
            {"tier": {"choice": "system2", "confidence": 0.95}, "effort": {"score": 2.1}, "trap_risk": {"noul": 0.30}, "needs_plan": {"noul": 0.30}},
        ],
    )
    pkg.register(ctx)
    req = {"model": "claude-opus-5.5", "reasoning_effort": "high", "messages": []}

    # Turn 1: starts S1 low -> 2 tool errors escalate to S2 xhigh
    ctx.hooks["pre_llm_call"](session_id="ses_decay", user_message="Run check", conversation_history=[], model="claude-opus-5.5")
    s1 = ctx.middleware["llm_request"](request=req, session_id="ses_decay", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=1)
    assert s1["request"]["reasoning_effort"] == "low"

    ctx.hooks["post_tool_call"](tool_name="terminal", result='{"exit_code": 1}', status="error", session_id="ses_decay")
    ctx.hooks["post_tool_call"](tool_name="terminal", result='{"exit_code": 1}', status="error", session_id="ses_decay")
    s2 = ctx.middleware["llm_request"](request=req, session_id="ses_decay", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=2)
    assert s2["request"]["reasoning_effort"] == "xhigh"
    assert "err_streak->s2" in s2["reason"]

    # 1st clean tool call -> still xhigh for verification pass (1 < 2)
    ctx.hooks["post_tool_call"](tool_name="patch", result='{"success": true}', status="ok", session_id="ses_decay")
    s3 = ctx.middleware["llm_request"](request=req, session_id="ses_decay", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=3)
    assert s3["request"]["reasoning_effort"] == "xhigh"
    assert "xhigh_decayed" not in s3["reason"]

    # 2nd consecutive clean tool call -> decays xhigh -> System-2 high (never drops below high!)
    ctx.hooks["post_tool_call"](tool_name="terminal", result='{"exit_code": 0}', status="ok", session_id="ses_decay")
    s4 = ctx.middleware["llm_request"](request=req, session_id="ses_decay", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=4)
    assert s4["request"]["reasoning_effort"] == "high"
    assert "tier=system2" in s4["reason"]
    assert "xhigh_decayed" in s4["reason"]

    # Another 2 consecutive errors in the SAME turn -> immediately re-escalates to xhigh!
    ctx.hooks["post_tool_call"](tool_name="terminal", result='{"exit_code": 1}', status="error", session_id="ses_decay")
    ctx.hooks["post_tool_call"](tool_name="terminal", result='{"exit_code": 1}', status="error", session_id="ses_decay")
    s5 = ctx.middleware["llm_request"](request=req, session_id="ses_decay", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=5)
    assert s5["request"]["reasoning_effort"] == "xhigh"
    assert "xhigh_decayed" not in s5["reason"]

    # Turn 2: explicit trismegistus_escalate MUST NEVER decay even after 3 consecutive clean tool calls
    ctx.hooks["pre_llm_call"](session_id="ses_exp", user_message="Inspect race condition", conversation_history=[], model="claude-opus-5.5")
    ctx.tools["trismegistus_escalate"]["handler"]({"reason": "memory ordering invariant"}, session_id="ses_exp")
    e1 = ctx.middleware["llm_request"](request=req, session_id="ses_exp", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=2)
    assert e1["request"]["reasoning_effort"] == "xhigh"
    for _ in range(3):
        ctx.hooks["post_tool_call"](tool_name="terminal", result='{"exit_code": 0}', status="ok", session_id="ses_exp")
    e2 = ctx.middleware["llm_request"](request=req, session_id="ses_exp", provider="copilot", model="claude-opus-5.5", api_mode="chat_completions", api_call_count=5)
    assert e2["request"]["reasoning_effort"] == "xhigh"
    assert "xhigh_decayed" not in e2["reason"]
