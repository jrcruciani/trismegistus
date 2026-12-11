---
name: trismegistus
description: "Use when escalating to System-2 reasoning, querying System-1 decisions, or routing subagents."
version: "1.1.0"
---

# Trismegistus v1.1.0 — Precision & Speed Cognitive Routing

Trismegistus pairs `Microsoft-Decision-1.1` on Microsoft Foundry (`0` output tokens, warm TLS Keep-Alive, multimodal + 32K context, optional same-model OpenRouter/Vercel failover) with deliberative frontier models across three stages: **Triage → Modulation → Call** (defaulting to non-mutating `shadow` mode until validated). Its sole objective is **wall-clock performance and precision** — never sacrificing correctness or warm KV-cache TTFT merely to save tokens or cost.

## How Dynamic Effort, Policy, Health, Critique & Step Pacing Work

- **Versioned Declarative Policies (`policies/default_v1.json`)**: Fast-path rules, precision gates, effort thresholds, and warm-cache continuity rules are loaded and validated as data at startup, tagging every turn with `(policy_version, rule_id)` in `ledger.db` (`/trismegistus policy`).
- **Sub-Millisecond S2 Fast-Path**: Unmistakable deep-engineering payloads (multi-hunk diffs, stacktraces with code, forced escalations, error streaks) route directly to System 2 (`high`/`xhigh`) in `0 ms` without paying network RTT. Never fast-paths down to System 1.
- **Asymmetric Precision Floor & Empirical Calibration**: Lowering effort requires calibrated confidence AND low `trap_risk` (auto-tuned per backend via empirical risk-aware 2D grid calibration and conservatively hardened by closed-loop false-S1 signals). Multimodal turns on text-only decision backends never downgrade blindly to System 1.
- **5-Rung Effort Ladder (`minimal`..`xhigh`) & Generation-Matched Peers**: Complex engineering tasks unlock `xhigh` reasoning on `gpt-5.4` (`/responses`) and Claude 5/5.5 (`/chat/completions`). In `tier_and_effort`, Claude 5.5 (`claude-opus-5.5` / `claude-sonnet-5.5`) pairs with `claude-haiku-5.5` for fast System-1 turns.
- **Warm-Cache Hysteresis + `task_shift` Continuity**: Preserves the warm root model on large contexts (`>= 24k` tokens, `< 270s`) and mid-size continuations of the same task (`>= 12k` tokens with low `task_shift`), while always allowing upward precision escalations.
- **Live Model Health Circuit-Breaker**: Automatically skips peers or delegation specialists in cooldown after entitlement (`400/403/404/422`) or repeated transient (`429/5xx/timeout`) failures, recording `skipped_model` and `fallback_reason` (`/trismegistus health`).
- **Opt-In Cross-Family Read-Only Critique (`critique_gate_enabled`)**: On long, verifiable System-2 coding turns with modified files, runs one bounded read-only review on a different model family (`trismegistus_critic_openai` for Claude roots; `trismegistus_critic_claude` for OpenAI/Gemini roots) without changing the root model or invalidating its KV-cache. Only nudges revision on concrete `blocking` defects.
- **Error-Streak `xhigh` Recovery Decay**: Automatic `error_streak_override` escalations to `xhigh` relax back to System-2 `high` after 2 consecutive clean tool calls (explicit `trismegistus_escalate` calls never decay).
- **Synthesis-Safe & Cache-Safe Step Pacing**: Paces only early small read-only scout steps (`read_streak <= 2`, `< 6000` chars, no stacktrace) on cache-resilient families (e.g., GPT-5.4 Responses), automatically restoring full `high`/`xhigh` effort **before** synthesis/editing and keeping Claude, Gemini, and MAI-Code effort steady to preserve prompt-cache breakpoints.

## When to Use `trismegistus_escalate`

Call `trismegistus_escalate(reason=...)` immediately when you encounter:

- Subtle race conditions, memory-ordering bugs, or cross-module state coupling.
- Security, authentication, cryptographic, or infrastructure invariants.
- Two consecutive failed hypotheses or unexpected test failures.

Escalating locks the remainder of the turn to System 2 at `xhigh` effort.

## When to Use `trismegistus_decide`

Call `trismegistus_decide` when you need calibrated probabilities (`0..1`) rather than free-form prose:

- **`noul`**: Binary risk/invariant gates (`p(true)`).
- **`choice`**: Closed-set selection with calibrated uncertainty (`top_probability`).
- **`score`**: Ordered rubric scoring (`0 .. K-1`).

## Specialty Subagent Routing (`delegate_task`)

When `delegation.backend: trismegistus` is active, `delegate_task` accepts `cognitive_tier` to match each subagent to the fastest/sharpest Copilot specialist:

- `"auto"` (default): `Microsoft-Decision-1.1` classifies each subagent's `goal` + `context` into one of the four lanes below (upgrading uncertain scouts to `deep_code`).
- `"fast_scout"`: `gemini-3-flash-preview` — parallel search, file discovery, mechanical extraction.
- `"deep_code"`: `gpt-5.4` (`xhigh` effort) — algorithms, root-cause debugging, concurrency, test fixing.
- `"architecture"`: `claude-sonnet-5` (`high` effort) — multi-module design, security/code review, synthesis.
- `"long_context"`: `gemini-3.1-pro-preview` (`high` effort) — large log, trace, or corpus cross-referencing.
