"""Cross-family read-only `critique_gate` for long, verifiable coding turns.

Design invariants (grounded in multi-model cache stability):
  - The root model NEVER changes — its conversation prefix and prompt KV-cache stay intact.
  - Only fires on opt-in (`critique_gate_enabled=True`), active modes (`mode != 'shadow'`),
    System-2 coding turns with real file edits (`changed_paths`), and long/verifiable work.
  - Strictly one-shot per turn (`critique_done:{turn_id}`) to prevent review loops.
  - Selects a read-only critic auxiliary slot from a DIFFERENT model family than the root
    (`claude` root -> `trismegistus_critic_openai`; `openai`/`gemini`/other -> `trismegistus_critic_claude`).
  - Only returns a `continue` nudge when the critic reports `verdict == "revise"` AND
    `severity == "blocking"` with concrete findings; all errors/timeouts fail open cleanly.
  - All outbound text and optional git diff excerpts are scrubbed with `redact_text(..., force=True)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import subprocess
import time
from typing import Any

from .compat import redact_text
from .contracts import TriageVerdict
from .health import ModelHealthTracker, classify_execution_error, get_health_tracker
from .policy import RoutingPolicy, load_default_policy
from .providers_adapter import model_family

logger = logging.getLogger("plugins.trismegistus")

CRITIC_TASK_OPENAI = "trismegistus_critic_openai"
CRITIC_TASK_CLAUDE = "trismegistus_critic_claude"
CRITIC_TASK_GENERIC = "trismegistus_critic"

DEFAULT_CRITIC_OPENAI_MODEL = "gpt-5.4"
DEFAULT_CRITIC_CLAUDE_MODEL = "claude-sonnet-5.5"

CRITIQUE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "revise"]},
        "severity": {"type": "string", "enum": ["none", "minor", "blocking"]},
        "summary": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "issue": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["path", "issue"],
            },
        },
    },
    "required": ["verdict", "severity", "findings"],
}

_CRITIQUE_INSTRUCTIONS = (
    "You are a strict read-only cross-family code reviewer auditing a coding agent's completed turn "
    "before it is returned to the user.\n"
    "Focus ONLY on concrete, high-impact blocking defects: logic bugs, subtle edge cases, broken "
    "invariants, concurrency/state hazards, security vulnerabilities, unaddressed requirements, or "
    "tests/claims that contradict the diff.\n"
    "Do NOT flag style nitpicks, formatting preferences, or speculative refactors.\n"
    "Return JSON matching the schema:\n"
    "- verdict='approve', severity='none' (or 'minor') when the change is sound.\n"
    "- verdict='revise', severity='blocking' ONLY when at least one concrete blocking defect exists, "
    "listing each finding with file path, exact issue, and concrete evidence."
)


@dataclass(frozen=True)
class CritiqueOutcome:
    ran: bool
    verdict: str  # "approve" | "revise_minor" | "revise_blocking" | "skipped_*" | "error"
    severity: str
    task_slot: str
    critic_model: str
    latency_ms: float
    summary: str = ""
    findings: tuple[dict[str, str], ...] = ()
    error: str = ""

    @property
    def should_continue(self) -> bool:
        return self.verdict == "revise_blocking" and bool(self.findings)


def select_cross_family_critic_slot(
    root_model: str,
    *,
    explicit_slot: str = "",
) -> tuple[str, str]:
    """Return `(auxiliary_task_slot, expected_critic_family)` strictly distinct from `root_model`."""
    override = str(explicit_slot or "").strip()
    if override:
        return override, "custom"
    fam = model_family(root_model)
    if fam == "claude":
        return CRITIC_TASK_OPENAI, "openai"
    return CRITIC_TASK_CLAUDE, "claude"


def should_trigger_critique(
    ctx: Any,
    verdict: TriageVerdict | None,
    *,
    coding: bool,
    changed_paths: list[str] | None,
    policy: RoutingPolicy | None = None,
) -> tuple[bool, str]:
    """Check whether `critique_gate` should run for the current `pre_verify` event."""
    mode = str(ctx.get_config("mode", default="shadow") or "shadow").strip()
    if mode == "shadow":
        return False, "shadow_mode"
    if not bool(ctx.get_config("critique_gate_enabled", default=False)):
        return False, "disabled"
    if not coding or not changed_paths:
        return False, "not_coding_edit"
    if verdict is None:
        return False, "no_verdict"
    if verdict.effective_tier != "system2":
        return False, "not_system2"

    done_key = f"critique_done:{verdict.turn_id}"
    if verdict.turn_id and bool(ctx.state.get(done_key, default=False)):
        return False, "already_ran"

    pol = policy or load_default_policy()
    min_files = max(1, int(ctx.get_config("critique_min_files", default=pol.critique_min_changed_files) or pol.critique_min_changed_files))
    min_steps = max(1, int(ctx.get_config("critique_min_steps", default=pol.critique_min_recorded_steps) or pol.critique_min_recorded_steps))
    min_plan = float(pol.critique_min_needs_plan_prob)

    qualifies = (
        len(changed_paths) >= min_files
        or int(verdict.recorded_steps or 0) >= min_steps
        or float(verdict.needs_plan_prob or 0.0) >= min_plan
    )
    if not qualifies:
        return False, "below_complexity_threshold"
    return True, "ok"


def _collect_redacted_git_diff(changed_paths: list[str], *, max_bytes: int = 12000) -> str:
    """Best-effort bounded, force-redacted `git diff` for modified files (never fails the gate)."""
    safe_paths = [str(p).strip() for p in changed_paths[:20] if str(p).strip() and not str(p).startswith("-")]
    if not safe_paths:
        return ""
    try:
        proc = subprocess.run(
            ["git", "diff", "--no-color", "--unified=3", "--", *safe_paths],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        raw = (proc.stdout or "").strip()
        if not raw:
            return ""
        clipped = raw[: max(500, int(max_bytes))]
        if len(raw) > len(clipped):
            clipped += "\n...[diff truncated]..."
        return redact_text(clipped)
    except Exception:
        return ""


def run_cross_family_critique(
    ctx: Any,
    verdict: TriageVerdict,
    *,
    root_model: str,
    changed_paths: list[str],
    final_response: str,
    user_excerpt: str = "",
    policy: RoutingPolicy | None = None,
    health_tracker: ModelHealthTracker | None = None,
    diff_excerpt: str | None = None,
) -> CritiqueOutcome:
    """Execute one bounded, read-only cross-family critique via Hermes's `ctx.llm.complete_structured`."""
    pol = policy or load_default_policy()
    tracker = health_tracker or get_health_tracker()
    health_enabled = bool(ctx.get_config("health_tracker_enabled", default=True))

    explicit_slot = str(ctx.get_config("critique_task_slot", default="") or "").strip()
    slot, _fam = select_cross_family_critic_slot(root_model, explicit_slot=explicit_slot)

    # Mark one-shot immediately before network call so retries/errors never loop.
    if verdict.turn_id:
        ctx.state.set(f"critique_done:{verdict.turn_id}", True)

    llm = getattr(ctx, "llm", None)
    if llm is None or not hasattr(llm, "complete_structured"):
        return CritiqueOutcome(
            ran=False,
            verdict="skipped_no_llm",
            severity="none",
            task_slot=slot,
            critic_model="",
            latency_ms=0.0,
            error="ctx.llm.complete_structured unavailable",
        )

    if health_enabled:
        healthy, why = tracker.is_healthy("auxiliary", slot)
        if not healthy:
            return CritiqueOutcome(
                ran=False,
                verdict="skipped_unhealthy",
                severity="none",
                task_slot=slot,
                critic_model="",
                latency_ms=0.0,
                error=why,
            )

    include_diff = bool(ctx.get_config("critique_include_git_diff", default=True))
    if diff_excerpt is None:
        safe_diff = _collect_redacted_git_diff(changed_paths, max_bytes=pol.critique_max_diff_bytes) if include_diff else ""
    else:
        safe_diff = redact_text(str(diff_excerpt)[: pol.critique_max_diff_bytes])

    review_payload: dict[str, Any] = {
        "root_model": str(root_model or ""),
        "changed_paths": [redact_text(str(p)) for p in changed_paths[:20]],
        "user_request_excerpt": redact_text(str(user_excerpt or "")[:2000]),
        "agent_final_response": redact_text(str(final_response or "")[:3000]),
    }
    if safe_diff:
        review_payload["git_diff_excerpt"] = safe_diff

    timeout = max(2.0, float(ctx.get_config("critique_timeout_seconds", default=15.0) or 15.0))
    max_tokens = max(256, int(ctx.get_config("critique_max_tokens", default=1024) or 1024))

    started = time.perf_counter()
    try:
        # Deliberately omit `temperature` so reasoning/Responses models (e.g. GPT-6) never 400.
        res = llm.complete_structured(
            instructions=_CRITIQUE_INSTRUCTIONS,
            input=[{"type": "text", "text": json.dumps(review_payload, ensure_ascii=False)}],
            json_schema=CRITIQUE_JSON_SCHEMA,
            schema_name="trismegistus.critique",
            purpose="trismegistus.critique",
            max_tokens=max_tokens,
            timeout=timeout,
            task=slot,
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if health_enabled:
            tracker.record_failure("auxiliary", slot, category=classify_execution_error(exc), error=str(exc))
        logger.warning("Trismegistus critique_gate (%s) failed open after %.0fms: %s", slot, elapsed_ms, exc)
        return CritiqueOutcome(
            ran=True,
            verdict="error",
            severity="none",
            task_slot=slot,
            critic_model="",
            latency_ms=elapsed_ms,
            error=redact_text(str(exc)[:200]),
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    critic_model = str(getattr(res, "model", "") or slot)
    parsed = getattr(res, "parsed", None)
    if not isinstance(parsed, dict):
        return CritiqueOutcome(
            ran=True,
            verdict="error",
            severity="none",
            task_slot=slot,
            critic_model=critic_model,
            latency_ms=elapsed_ms,
            error="Critique structured output was empty",
        )

    if health_enabled:
        tracker.record_success("auxiliary", slot)

    raw_verdict = str(parsed.get("verdict") or "approve").strip().lower()
    severity = str(parsed.get("severity") or "none").strip().lower()
    summary = redact_text(str(parsed.get("summary") or "")[:400])

    cleaned_findings: list[dict[str, str]] = []
    raw_findings = parsed.get("findings")
    if isinstance(raw_findings, list):
        for item in raw_findings[:5]:
            if not isinstance(item, dict):
                continue
            path = redact_text(str(item.get("path") or "").strip()[:200])
            issue = redact_text(str(item.get("issue") or "").strip()[:300])
            evidence = redact_text(str(item.get("evidence") or "").strip()[:300])
            if issue:
                cleaned_findings.append({"path": path or "(general)", "issue": issue, "evidence": evidence})

    if raw_verdict == "revise" and severity == "blocking" and cleaned_findings:
        norm_verdict = "revise_blocking"
    elif raw_verdict == "revise":
        norm_verdict = "revise_minor"
    else:
        norm_verdict = "approve"

    return CritiqueOutcome(
        ran=True,
        verdict=norm_verdict,
        severity=severity,
        task_slot=slot,
        critic_model=critic_model,
        latency_ms=elapsed_ms,
        summary=summary,
        findings=tuple(cleaned_findings),
    )


def format_critique_nudge(outcome: CritiqueOutcome) -> str:
    """Format a terse, actionable blocking review message injected back into the root model."""
    lines = [
        f"Trismegistus Cross-Family Critique ({outcome.critic_model or outcome.task_slot}) "
        "flagged blocking defect(s) before completion:"
    ]
    for idx, f in enumerate(outcome.findings, 1):
        ev = f" — evidence: {f['evidence']}" if f.get("evidence") else ""
        lines.append(f"{idx}. [{f['path']}] {f['issue']}{ev}")
    lines.append(
        "Verify each finding directly against the code/tests. Fix valid defects and re-run checks, "
        "or cite concrete evidence if a finding is a false positive."
    )
    return "\n".join(lines)
