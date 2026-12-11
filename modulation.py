"""Stage 2 (Modulation) & Stage 3 (Execution): wire-safe request shaping, dynamic step pacing, and fail-open execution."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from .contracts import TriageVerdict
from .copilot_lanes import (
    apply_effort_to_request,
    can_safely_swap_model,
    default_copilot_peer,
    infer_copilot_api_mode,
    normalize_copilot_model,
    preserves_cache_on_effort_change,
)
from .health import ModelHealthTracker, classify_execution_error, get_health_tracker
from .policy import load_active_policy
from .providers_adapter import EFFORT_ORDER, get_provider_adapter

logger = logging.getLogger("plugins.trismegistus")


def _estimate_request_tokens(request: dict[str, Any]) -> int:
    """Fast, zero-allocation-heavy token estimate (~4 chars/token) for warm-cache hysteresis."""
    total_chars = 0

    def _walk(obj: Any, depth: int = 0) -> None:
        nonlocal total_chars
        if depth > 6 or total_chars >= 1_200_000:
            return
        if isinstance(obj, str):
            total_chars += len(obj)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item, depth + 1)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("content", "text", "arguments", "output", "input", "messages", "tools", "system"):
                    _walk(v, depth + 1)

    _walk(request)
    return total_chars // 4


class TurnSessionRegistry:
    """Thread-safe in-memory store of active `TriageVerdict` per session/turn."""

    def __init__(self, max_sessions: int = 256) -> None:
        self._lock = threading.Lock()
        self._verdicts: dict[str, TriageVerdict] = {}
        self._max_sessions = max_sessions

    def put(self, session_id: str, verdict: TriageVerdict) -> None:
        key = session_id or "_default"
        with self._lock:
            if key not in self._verdicts and len(self._verdicts) >= self._max_sessions:
                oldest = next(iter(self._verdicts))
                self._verdicts.pop(oldest, None)
            self._verdicts[key] = verdict

    def get(self, session_id: str) -> TriageVerdict | None:
        key = session_id or "_default"
        with self._lock:
            return self._verdicts.get(key)


def _pace_effort_for_step(
    base_effort: str,
    *,
    api_call_count: int,
    last_phase: str,
    read_streak: int,
    max_paced_reads: int = 2,
    last_read_chars: int = 0,
    last_read_complex: bool = False,
    cache_safe: bool = True,
    dense_read_chars: int = 6000,
) -> tuple[str, bool]:
    """Precision-first Dynamic Intra-Turn Step Pacing:

    - Call 1 (initial planning): full `base_effort` (`high` / `xhigh`).
    - Early intermediate calls (`read_streak` in `1..max_paced_reads`) immediately following small,
      clean read-only scout tools on cache-resilient families (e.g. OpenAI Responses / GPT-5+):
      pace down (`xhigh` -> `medium`, `high`/`medium` -> `low`) to cut 5-12s of redundant hidden
      thinking per scout call while keeping the exact same model and warm KV cache.
    - Synthesis / dense-read protection: once `read_streak > max_paced_reads`, or the last read
      returned a large/complex block (`>= dense_read_chars` chars or embedded error/stacktrace), restore full
      `base_effort` BEFORE the synthesis/patch step so root-cause diagnosis is never degraded.
    - Prompt-cache protection: when `cache_safe=False` (e.g. Claude, where effort changes alter the
      rendered prefix and can invalidate cache breakpoints), keep `base_effort` stable for lower TTFT.
    """
    if not cache_safe:
        return base_effort, False
    if api_call_count <= 1 or last_phase != "scout" or read_streak < 1:
        return base_effort, False
    if read_streak > max(1, int(max_paced_reads)):
        return base_effort, False
    if last_read_complex or last_read_chars >= max(500, int(dense_read_chars)):
        return base_effort, False
    if base_effort in ("xhigh", "max"):
        return "medium", True
    if base_effort in ("high", "medium"):
        return "low", True
    return base_effort, False


def modulate_llm_request(
    ctx: Any,
    registry: TurnSessionRegistry,
    *,
    request: dict[str, Any],
    session_id: str = "",
    provider: str = "",
    model: str = "",
    api_mode: str = "",
    api_call_count: int = 0,
) -> dict[str, Any] | None:
    """Stage 2 (`llm_request` middleware): apply effort, step pacing, & wire-safe Copilot model selection."""
    verdict = registry.get(session_id)
    if verdict is None:
        return None

    active_policy = load_active_policy(ctx)[0]
    mode = str(ctx.get_config("mode", default="shadow") or "shadow").strip()
    sticky_s2 = bool(ctx.get_config("sticky_system2_within_turn", default=True))
    step_pacing = bool(ctx.get_config("step_pacing_enabled", default=True))
    max_paced_reads = max(1, int(ctx.get_config("step_pacing_max_reads", default=2) or 2))
    protect_claude_cache = bool(ctx.get_config("step_pacing_protect_claude_cache", default=True))
    err_cap = max(1, int(ctx.get_config("escalate_after_errors", default=2) or 2))
    warm_cache_hysteresis = bool(ctx.get_config("warm_cache_hysteresis_enabled", default=True))
    warm_cache_ttl_s = max(0.0, float(ctx.get_config("warm_cache_ttl_seconds", default=270.0) or 0.0))
    warm_cache_min_tokens = max(0, int(ctx.get_config("warm_cache_min_tokens", default=24000) or 0))
    xhigh_recovery_successes = max(0, int(ctx.get_config("xhigh_recovery_successes", default=2) or 0))
    health_enabled = bool(ctx.get_config("health_tracker_enabled", default=True))

    err_streak = int(ctx.state.get(f"err_streak:{session_id}", default=0) or 0) if session_id else 0
    forced_s2 = bool(ctx.state.get(f"force_s2:{session_id}", default=False)) if session_id else False
    last_phase = str(ctx.state.get(f"last_phase:{session_id}", default="turn_start") or "turn_start") if session_id else "turn_start"
    read_streak = int(ctx.state.get(f"read_streak:{session_id}", default=0) or 0) if session_id else 0
    last_read_chars = int(ctx.state.get(f"last_read_chars:{session_id}", default=0) or 0) if session_id else 0
    last_read_complex = bool(ctx.state.get(f"last_read_complex:{session_id}", default=False)) if session_id else False
    ok_streak_after_err = int(ctx.state.get(f"ok_streak_after_err:{session_id}", default=0) or 0) if session_id else 0
    err_escalated_turn = bool(ctx.state.get(f"err_escalated_turn:{session_id}", default=False)) if session_id else False

    verdict.step_paced = False

    if err_streak >= err_cap or forced_s2:
        verdict.effective_tier = "system2"
        verdict.effective_effort = "xhigh"
        verdict.error_streak_override = verdict.error_streak_override or (err_streak >= err_cap)
        verdict.sticky_override = verdict.sticky_override or forced_s2
        verdict.xhigh_decayed = False
        if forced_s2:
            verdict.explicit_escalation = True
            if session_id:
                ctx.state.set(f"force_s2:{session_id}", False)
                ctx.state.set(f"err_escalated_turn:{session_id}", False)
                ctx.state.set(f"ok_streak_after_err:{session_id}", 0)
        elif session_id and not verdict.explicit_escalation:
            ctx.state.set(f"err_escalated_turn:{session_id}", True)
            ctx.state.set(f"ok_streak_after_err:{session_id}", 0)
    elif (
        xhigh_recovery_successes > 0
        and verdict.error_streak_override
        and not verdict.explicit_escalation
        and err_escalated_turn
        and verdict.effective_effort == "xhigh"
        and ok_streak_after_err >= xhigh_recovery_successes
    ):
        # Confirmed tool recovery after error-streak escalation: relax xhigh -> high (always stays System 2).
        verdict.effective_tier = "system2"
        verdict.effective_effort = "high"
        verdict.xhigh_decayed = True
        if session_id:
            ctx.state.set(f"err_escalated_turn:{session_id}", False)
            ctx.state.set(f"ok_streak_after_err:{session_id}", 0)
        if sticky_s2 and api_call_count > 1:
            verdict.sticky_override = True
    elif sticky_s2 and api_call_count > 1 and verdict.effective_tier == "system2":
        verdict.sticky_override = True

    active_provider = str(provider or "").strip().lower()
    current_model = str(request.get("model") or model or "").strip()
    adapter = get_provider_adapter(active_provider, api_mode)
    if api_mode:
        effective_wire = str(api_mode).strip()
    else:
        effective_wire = adapter.infer_api_mode(current_model, request)

    cache_safe = (
        True
        if not protect_claude_cache
        else preserves_cache_on_effort_change(
            current_model,
            provider=active_provider,
            api_mode=effective_wire,
            request=request,
        )
    )

    step_effort = verdict.effective_effort
    if step_pacing and err_streak == 0 and not forced_s2:
        step_effort, paced = _pace_effort_for_step(
            verdict.effective_effort,
            api_call_count=api_call_count,
            last_phase=last_phase,
            read_streak=read_streak,
            max_paced_reads=max_paced_reads,
            last_read_chars=last_read_chars,
            last_read_complex=last_read_complex,
            cache_safe=cache_safe,
            dense_read_chars=active_policy.dense_read_chars,
        )
        verdict.step_paced = paced

    cfg_s1 = str(ctx.get_config("system1_model", default="") or "").strip()
    cfg_s2 = str(ctx.get_config("system2_model", default="") or "").strip()
    if verdict.effective_tier == "system1":
        candidate_model = cfg_s1 or (
            default_copilot_peer(current_model, "system1", effective_wire)
            if active_provider in ("copilot", "github-copilot", "github")
            else current_model
        )
    else:
        candidate_model = cfg_s2 or (
            default_copilot_peer(current_model, "system2", effective_wire)
            if active_provider in ("copilot", "github-copilot", "github")
            else current_model
        )

    if active_provider in ("copilot", "github-copilot", "github"):
        candidate_model = normalize_copilot_model(candidate_model)

    if mode == "shadow":
        verdict.applied_model = current_model
        verdict.applied_effort = f"shadow({step_effort})"
        return {
            "request": dict(request),
            "source": "trismegistus",
            "reason": f"shadow:{verdict.summary_tag()} step_effort={step_effort} would_model={candidate_model}",
        }

    # Warm-cache hysteresis (turn entry only): preserve warm KV-cache on large contexts for faster TTFT
    # without ever blocking upward precision escalations or trapping sessions in slow xhigh.
    # Also honors `task_shift` continuity on mid-size warm sessions ("switch only when it pays").
    warm_cache_active = False
    warm_cache_reason = "warm_cache_hold(model)"
    last_applied_model = ""
    last_applied_effort = ""
    if warm_cache_hysteresis and session_id and api_call_count <= 1 and warm_cache_ttl_s > 0.0:
        last_ts = float(ctx.state.get(f"last_api_ts:{session_id}", default=0.0) or 0.0)
        if last_ts > 0.0 and 0.0 <= (time.time() - last_ts) <= warm_cache_ttl_s:
            last_ctx_tok = int(ctx.state.get(f"last_context_tokens:{session_id}", default=0) or 0)
            ctx_tokens = max(last_ctx_tok, _estimate_request_tokens(request))
            history_len = int(ctx.state.get(f"last_history_len:{session_id}", default=0) or 0)
            mid_ctx_min = min(warm_cache_min_tokens, active_policy.task_shift_mid_context_min_tokens)
            low_task_shift = (
                history_len > 0
                and verdict.task_shift_prob < active_policy.task_shift_hold_threshold
            )
            if ctx_tokens >= warm_cache_min_tokens:
                warm_cache_active = True
                warm_cache_reason = "warm_cache_hold(model)"
            elif ctx_tokens >= mid_ctx_min and low_task_shift:
                warm_cache_active = True
                warm_cache_reason = "warm_cache_hold(task_continuity)"

            if warm_cache_active:
                last_applied_model = str(ctx.state.get(f"last_applied_model:{session_id}", default="") or "").strip()
                last_applied_effort = (
                    str(ctx.state.get(f"last_applied_effort:{session_id}", default="") or "").strip().lower()
                )

    chosen_model = current_model
    guard_notes: list[str] = []
    has_model_cap = True
    if hasattr(ctx, "has_capability"):
        try:
            probe_cap = ctx.has_capability("llm.model_override")
            if isinstance(probe_cap, bool):
                has_model_cap = probe_cap
        except Exception:
            has_model_cap = True

    if mode == "tier_and_effort" and candidate_model and candidate_model != current_model:
        if (
            verdict.effective_tier == "system1"
            and (
                (warm_cache_active and last_applied_model == current_model)
                or (api_call_count > 1 and verdict.cache_held)
            )
        ):
            verdict.cache_held = True
            guard_notes.append(warm_cache_reason)
        elif not has_model_cap:
            verdict.wire_guarded = True
            guard_notes.append("missing_capability(llm.model_override)")
        else:
            health_ok = True
            health_why = "ok"
            if health_enabled:
                health_ok, health_why = get_health_tracker().is_healthy(active_provider, candidate_model)
            if not health_ok:
                verdict.skipped_model = candidate_model
                verdict.fallback_reason = health_why
                guard_notes.append(f"health_skip({candidate_model}:{health_why})")
            else:
                safe, why = can_safely_swap_model(
                    provider=active_provider,
                    api_mode=effective_wire,
                    current_model=current_model,
                    candidate_model=candidate_model,
                    request=request,
                )
                if safe:
                    chosen_model = candidate_model
                else:
                    verdict.wire_guarded = True
                    guard_notes.append(why)

    if (
        warm_cache_active
        and not cache_safe
        and chosen_model == last_applied_model
        and last_applied_effort in ("medium", "high")
        and step_effort in EFFORT_ORDER
        and EFFORT_ORDER.index(step_effort) < EFFORT_ORDER.index(last_applied_effort)
    ):
        step_effort = last_applied_effort
        verdict.effective_effort = last_applied_effort
        verdict.cache_held = True
        guard_notes.append(f"warm_cache_hold(effort={last_applied_effort})")

    updated = dict(request)
    if chosen_model and chosen_model != current_model:
        updated["model"] = chosen_model

    updated, applied_effort = apply_effort_to_request(
        updated,
        effort=step_effort,
        effective_model=chosen_model or current_model,
        provider=active_provider,
        api_mode=effective_wire,
    )

    verdict.applied_model = chosen_model
    verdict.applied_effort = applied_effort or "native"

    reason = f"{mode}:{verdict.summary_tag()} applied_effort={verdict.applied_effort} model={chosen_model}"
    if guard_notes:
        reason = f"{reason} guard={','.join(guard_notes)}"

    return {
        "request": updated,
        "source": "trismegistus",
        "reason": reason,
    }


def execute_with_failopen(
    *,
    request: dict[str, Any],
    original_request: dict[str, Any] | None,
    next_call: Any,
    provider: str = "",
    verdict: TriageVerdict | None = None,
    health_tracker: ModelHealthTracker | None = None,
    health_enabled: bool = True,
) -> Any:
    """Stage 3 (`llm_execution` middleware): execute call, track live model health, and fail-open."""
    orig_model = str((original_request or {}).get("model") or "").strip()
    req_model = str(request.get("model") or "").strip()
    swapped_model = bool(orig_model and req_model and orig_model != req_model)
    tracker = (health_tracker or get_health_tracker()) if health_enabled else None

    started = time.perf_counter()
    try:
        res = next_call(request)
        if tracker is not None and req_model:
            tracker.record_success(provider, req_model)
        return res
    except Exception as exc:
        category = classify_execution_error(exc)
        if tracker is not None and req_model and category in ("entitlement", "rate_limit", "server_error", "timeout"):
            tracker.record_failure(provider, req_model, category=category, error=str(exc))

        recoverable_swap_err = category in ("entitlement", "rate_limit", "server_error", "timeout")
        if swapped_model and original_request and recoverable_swap_err:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if verdict is not None:
                verdict.skipped_model = req_model
                verdict.fallback_reason = f"failopen:{category}"
                verdict.applied_model = orig_model
            logger.warning(
                "Trismegistus model %r rejected after %.0fms (%s); failing open to session model %r",
                req_model,
                elapsed_ms,
                exc,
                orig_model,
            )
            fallback_res = next_call(dict(original_request))
            if tracker is not None and orig_model:
                tracker.record_success(provider, orig_model)
            return fallback_res
        raise
