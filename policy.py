"""Declarative, versioned routing policies with startup validation and traceable `rule_id`s.

Inspired by production multi-model routers where policy tables are shipped as validated data
rather than scattered conditionals, while preserving Trismegistus's precision-first invariants:
  - Fast-path rules only ever escalate UPWARD to System 2.
  - Invalid custom policy overrides fail open safely to the bundled `policies/default_v1.json`.
  - Every routing decision records `(policy_version, rule_id)` for ledger audit & replay diffs.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

from .compat import plugin_data_dir

logger = logging.getLogger("plugins.trismegistus")

ALLOWED_DIMENSIONS: frozenset[str] = frozenset(
    {"tier", "effort", "trap_risk", "needs_plan", "task_shift"}
)
ALLOWED_FAST_PATH_KINDS: frozenset[str] = frozenset(
    {"multi_hunk_diff", "stacktrace_debug", "multimodal_blind_guard", "large_multifile_code"}
)
ALLOWED_EFFORTS: frozenset[str] = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policies" / "default_v1.json"
USER_POLICY_FILENAME = "policy.json"


class PolicyValidationError(ValueError):
    """Raised when a declarative policy file violates schema or precision invariants."""


@dataclass(frozen=True)
class FastPathRule:
    rule_id: str
    kind: str
    effort: str
    min_diff_hunks: int = 3
    min_chars_without_code: int = 600
    max_text_chars: int = 160
    min_chars: int = 4500
    min_mentioned_files: int = 3


@dataclass(frozen=True)
class RoutingPolicy:
    schema_version: int
    policy_version: str
    source: str
    dimensions: tuple[str, ...]
    fast_path_rules: tuple[FastPathRule, ...]
    effort_floor: float = 1.85
    xhigh_score_threshold: float = 3.35
    xhigh_trap_score_threshold: float = 2.80
    xhigh_trap_prob_threshold: float = 0.55
    s2_trap_high_effort_threshold: float = 0.60
    plan_note_threshold: float = 0.85
    dense_read_chars: int = 6000
    task_shift_hold_threshold: float = 0.35
    task_shift_mid_context_min_tokens: int = 12000
    critique_min_changed_files: int = 2
    critique_min_recorded_steps: int = 3
    critique_min_needs_plan_prob: float = 0.75
    critique_max_diff_bytes: int = 12000


_DEFAULT_POLICY_CACHE: RoutingPolicy | None = None


def _require_float_range(obj: dict[str, Any], key: str, lo: float, hi: float, default: float) -> float:
    raw = obj.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise PolicyValidationError(f"Policy field {key!r} must be numeric, got {raw!r}")
    val = float(raw)
    if not (lo <= val <= hi):
        raise PolicyValidationError(f"Policy field {key!r}={val} out of valid range [{lo}, {hi}]")
    return val


def _require_int_min(obj: dict[str, Any], key: str, lo: int, default: int) -> int:
    raw = obj.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise PolicyValidationError(f"Policy field {key!r} must be an integer, got {raw!r}")
    if raw < lo:
        raise PolicyValidationError(f"Policy field {key!r}={raw} must be >= {lo}")
    return int(raw)


def validate_policy_dict(data: Any, *, source: str = "inline") -> RoutingPolicy:
    """Validate raw policy JSON dict and return an immutable `RoutingPolicy`."""
    if not isinstance(data, dict):
        raise PolicyValidationError("Policy payload must be a JSON object")

    schema_version = _require_int_min(data, "schema_version", 1, 1)
    if schema_version != 1:
        raise PolicyValidationError(f"Unsupported policy schema_version: {schema_version}")

    policy_version = str(data.get("policy_version") or "").strip()
    if not policy_version:
        raise PolicyValidationError("Policy must declare a non-empty 'policy_version'")

    raw_dims = data.get("dimensions")
    if not isinstance(raw_dims, list) or not raw_dims:
        raise PolicyValidationError("Policy must declare a non-empty 'dimensions' list")
    dims: list[str] = []
    for dim in raw_dims:
        d = str(dim or "").strip()
        if d not in ALLOWED_DIMENSIONS:
            raise PolicyValidationError(f"Unknown policy dimension: {d!r}")
        if d not in dims:
            dims.append(d)
    for required_dim in ("tier", "effort", "trap_risk", "needs_plan"):
        if required_dim not in dims:
            raise PolicyValidationError(f"Policy missing required dimension {required_dim!r}")

    raw_fp = data.get("fast_path_rules")
    if not isinstance(raw_fp, list):
        raise PolicyValidationError("Policy 'fast_path_rules' must be a list")

    seen_rule_ids: set[str] = set()
    fp_rules: list[FastPathRule] = []
    for idx, item in enumerate(raw_fp):
        if not isinstance(item, dict):
            raise PolicyValidationError(f"fast_path_rules[{idx}] must be an object")
        rid = str(item.get("rule_id") or "").strip()
        if not rid:
            raise PolicyValidationError(f"fast_path_rules[{idx}] missing non-empty 'rule_id'")
        if rid in seen_rule_ids:
            raise PolicyValidationError(f"Duplicate fast-path rule_id: {rid!r}")
        seen_rule_ids.add(rid)

        kind = str(item.get("kind") or "").strip()
        if kind not in ALLOWED_FAST_PATH_KINDS:
            raise PolicyValidationError(f"Unknown fast-path rule kind {kind!r} in rule {rid!r}")

        effort = str(item.get("effort") or "").strip().lower()
        if effort not in ALLOWED_EFFORTS or effort in ("minimal", "low"):
            # Precision invariant: fast-path rules never downgrade below System-2 medium/high/xhigh.
            raise PolicyValidationError(
                f"Fast-path rule {rid!r} effort must be System-2 ('medium'|'high'|'xhigh'|'max'), got {effort!r}"
            )

        fp_rules.append(
            FastPathRule(
                rule_id=rid,
                kind=kind,
                effort=effort,
                min_diff_hunks=_require_int_min(item, "min_diff_hunks", 1, 3),
                min_chars_without_code=_require_int_min(item, "min_chars_without_code", 0, 600),
                max_text_chars=_require_int_min(item, "max_text_chars", 0, 160),
                min_chars=_require_int_min(item, "min_chars", 100, 4500),
                min_mentioned_files=_require_int_min(item, "min_mentioned_files", 1, 3),
            )
        )

    gates = data.get("triage_gates") if isinstance(data.get("triage_gates"), dict) else {}
    pacing = data.get("step_pacing") if isinstance(data.get("step_pacing"), dict) else {}
    warm = data.get("warm_cache") if isinstance(data.get("warm_cache"), dict) else {}
    crit = data.get("critique_gate") if isinstance(data.get("critique_gate"), dict) else {}

    return RoutingPolicy(
        schema_version=schema_version,
        policy_version=policy_version,
        source=source,
        dimensions=tuple(dims),
        fast_path_rules=tuple(fp_rules),
        effort_floor=_require_float_range(gates, "effort_floor", 0.5, 4.0, 1.85),
        xhigh_score_threshold=_require_float_range(gates, "xhigh_score_threshold", 2.0, 4.0, 3.35),
        xhigh_trap_score_threshold=_require_float_range(gates, "xhigh_trap_score_threshold", 1.5, 4.0, 2.80),
        xhigh_trap_prob_threshold=_require_float_range(gates, "xhigh_trap_prob_threshold", 0.1, 1.0, 0.55),
        s2_trap_high_effort_threshold=_require_float_range(gates, "s2_trap_high_effort_threshold", 0.1, 1.0, 0.60),
        plan_note_threshold=_require_float_range(gates, "plan_note_threshold", 0.1, 1.0, 0.85),
        dense_read_chars=_require_int_min(pacing, "dense_read_chars", 500, 6000),
        task_shift_hold_threshold=_require_float_range(warm, "task_shift_hold_threshold", 0.0, 1.0, 0.35),
        task_shift_mid_context_min_tokens=_require_int_min(warm, "task_shift_mid_context_min_tokens", 1000, 12000),
        critique_min_changed_files=_require_int_min(crit, "min_changed_files", 1, 2),
        critique_min_recorded_steps=_require_int_min(crit, "min_recorded_steps", 1, 3),
        critique_min_needs_plan_prob=_require_float_range(crit, "min_needs_plan_prob", 0.0, 1.0, 0.75),
        critique_max_diff_bytes=_require_int_min(crit, "max_diff_bytes", 1000, 12000),
    )


def load_policy_file(path: str | Path, *, source: str | None = None) -> RoutingPolicy:
    """Read and validate a JSON policy file from disk."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return validate_policy_dict(raw, source=source or str(p))


def load_default_policy() -> RoutingPolicy:
    """Return the bundled validated `policies/default_v1.json` policy."""
    global _DEFAULT_POLICY_CACHE
    if _DEFAULT_POLICY_CACHE is None:
        _DEFAULT_POLICY_CACHE = load_policy_file(DEFAULT_POLICY_PATH, source="bundled:default_v1")
    return _DEFAULT_POLICY_CACHE


def load_active_policy(
    ctx: Any | None = None,
    *,
    policy_path: str | Path | None = None,
) -> tuple[RoutingPolicy, str | None]:
    """Load the active routing policy with safe fail-open to `policies/default_v1.json`.

    Resolution order:
    1. Explicit `policy_path` argument or `ctx.get_config("policy_path")`.
    2. Profile-scoped override `<HERMES_HOME>/plugin-data/trismegistus/policy.json` if present.
    3. Bundled `policies/default_v1.json`.
    """
    explicit = str(policy_path or "").strip()
    if not explicit and ctx is not None:
        try:
            explicit = str(ctx.get_config("policy_path", default="") or "").strip()
        except Exception:
            explicit = ""

    candidate: Path | None = None
    label = ""
    if explicit:
        candidate = Path(explicit).expanduser()
        label = f"config:{candidate.name}"
    else:
        user_override = plugin_data_dir("trismegistus") / USER_POLICY_FILENAME
        if user_override.is_file():
            candidate = user_override
            label = f"profile:{USER_POLICY_FILENAME}"

    if candidate is not None:
        try:
            return load_policy_file(candidate, source=label), None
        except Exception as exc:
            warning = f"Invalid routing policy at {candidate}: {exc}; falling back to bundled default"
            logger.warning("Trismegistus %s", warning)
            return load_default_policy(), warning

    return load_default_policy(), None


def evaluate_fast_path_rules(
    policy: RoutingPolicy,
    raw_text: str,
    meta: dict[str, Any],
    *,
    backend_supports_multimodal: bool,
) -> tuple[bool, str, str, str]:
    """Evaluate ordered declarative S2 fast-path rules.

    Returns `(triggered, reason, effort, rule_id)`. Never fast-paths downward to System 1.
    """
    char_len = int(meta.get("char_length", 0) or 0)
    diff_hunks = int(meta.get("diff_hunk_count", 0) or 0)
    mentioned_files = int(meta.get("mentioned_files_count", 0) or 0)
    has_code = bool(meta.get("has_code_blocks"))
    has_stacktrace = bool(meta.get("has_stacktrace"))
    has_diff = bool(meta.get("has_diff"))
    has_images = bool(meta.get("has_images"))

    for rule in policy.fast_path_rules:
        if rule.kind == "multi_hunk_diff":
            if has_diff and diff_hunks >= rule.min_diff_hunks:
                return True, "multi_hunk_diff", rule.effort, rule.rule_id
        elif rule.kind == "stacktrace_debug":
            if has_stacktrace and (has_code or char_len >= rule.min_chars_without_code):
                return True, "stacktrace_debug", rule.effort, rule.rule_id
        elif rule.kind == "multimodal_blind_guard":
            text_len = meta.get("text_without_image_markers_len")
            effective_text_len = int(text_len) if isinstance(text_len, int) else len(raw_text.strip())
            if has_images and not backend_supports_multimodal and effective_text_len < rule.max_text_chars:
                return True, "multimodal_blind_guard", rule.effort, rule.rule_id
        elif rule.kind == "large_multifile_code":
            if char_len >= rule.min_chars and has_code and mentioned_files >= rule.min_mentioned_files:
                return True, "large_multifile_code", rule.effort, rule.rule_id

    return False, "", "", ""
