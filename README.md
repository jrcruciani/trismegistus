# Trismegistus (`v1.1.0`)

**Precision & speed System-1 / System-2 cognitive router for [Hermes Agent](https://github.com/NousResearch/hermes-agent)** (`Triage → Modulation → Call`).

> **Design objective:** Precision and wall-clock performance first — never sacrificing correctness, never breaking a warm prompt KV-cache, and never downgrading models merely to cut cost or token count. Tokens are only reduced when doing so produces a faster result at equal or higher precision.
>
> **Reference design:** Trismegistus was designed and tuned for **GitHub Copilot as the execution provider** and **Microsoft Foundry / `Microsoft-Decision-1.1` as the decision backend** (with optional same-model failover to OpenRouter / Vercel `Microsoft-Decision-1.1`). First-class provider adapters (`providers_adapter.py`) cover Copilot, OpenAI/Azure, Anthropic (cache-safe adaptive thinking), and Gemini, while unknown providers default to **safe passthrough** with universal signed replay-carrier guards.
>
> For provider-neutral planning, safe rollout guidance, and multi-provider delegation routes, see [Recommendations for Other Providers](docs/other-providers.md).

The reference configuration pairs **Microsoft-Decision-1.1 on Microsoft Foundry** (`0` output tokens, warm TLS Keep-Alive, multimodal + 32K context) with deliberative **frontier models on GitHub Copilot**, backed by versioned declarative routing policies, live model health circuit-breakers, optional cross-family read-only critique, empirical risk-aware threshold calibration, closed-loop false-S1 hardening, and measured KV-cache telemetry.

---

## Architecture: Precision + Speed Across Three Stages

```text
1. TRIAGE + POLICY (<1ms / ~110ms warm)   2. MODULATION + HEALTH (KV-Safe)       3. EXECUTION, CRITIQUE & TELEMETRY
───────────────────────────────────────   ────────────────────────────────────   ────────────────────────────────────
pre_llm_call / pre_tool_call              llm_request middleware                 llm_execution + pre_verify + post_api
• Declarative policy (default_v1.json)    • ProviderAdapter dispatch:            • Fail-open + ModelHealthTracker
  validated at startup + exact rule_id      Copilot, OpenAI, Anthropic,            (entitlement/429/5xx/timeout)
• Sub-ms S2 Fast-Path (active modes)        Gemini, Passthrough                  • Pre-Verify QA Gate (default ON)
• 5 questions in 1 forward pass:          • Live health circuit-breaker skips    • Opt-in Cross-Family Critique Gate:
  tier, effort, trap_risk, needs_plan,      degraded peers before calling          read-only review via ctx.llm while
  task_shift (0 output tokens)            • Warm-cache + task_shift continuity     keeping root model KV-cache intact
• Empirical 2D thresholds + closed-loop   • Synthesis- & cache-safe Step Pacing  • Multi-provider Specialty Delegation
```

---

## Key Capabilities & Resilience (`v1.1.0`)

1. **Zero-Generation Multimodal Triage + Versioned Declarative Policies (`policy.py` / `policies/default_v1.json` / `triage.py`)**:
   - `Microsoft-Decision-1.1` evaluates **five orthogonal questions in a single forward pass** (`tier`, `effort`, `trap_risk`, `needs_plan`, `task_shift`) with `0` generated tokens (`$0.042 / 1M` input tokens).
   - Fast-path rules, precision gates, effort ladder thresholds, warm-cache continuity cutoffs, and critique-gate triggers live in validated JSON data (`policies/default_v1.json`, overridable via `policy_path` or `<HERMES_HOME>/plugin-data/trismegistus/policy.json` with fail-open to the bundled default). Every decision records `(policy_version, rule_id)` in `ledger.db` and supports `--policy` replay in `benchmarks/run_heldout.py`.
   - Preserves **Head + Tail** (60% start + 40% end, default `4000` chars) plus structural signals (`has_images`, `has_stacktrace`, `has_diff`, `has_code_blocks`), detects both structured multimodal content blocks and inline `@image:` desktop/CLI attachment markers, forwards bounded HTTPS/data image attachments to multimodal Decision-1.1 backends, and vetoes blind S1 downgrades whenever the decision backend cannot inspect the image (text-only backends or unforwarded local `@image:` paths).
   - Supports **same-model failover** (`secondary_systemone_endpoint`: `'openrouter'`, `'vercel'`, or secondary Foundry URL) on `429`/`401`/timeout without losing probability calibration.
   - `LocalLogitsBackend` evaluates all questions **concurrently** (`ThreadPoolExecutor`) under a single global wall-clock deadline.
2. **Sub-Millisecond S2 Fast-Path, Warm-Cache + `task_shift` Continuity, Health Circuit-Breaker & Recovery Decay (`modulation.py` / `health.py`)**:
   - In active modes, skips triage RTT (`0ms`) when `forced_s2`, `err_streak`, multi-hunk diffs, or stacktrace debug payloads already mandate System 2 (never fast-paths downward to System 1).
   - **Synthesis-safe Step Pacing**: paces only early small read-only scout steps (`read_streak <= step_pacing_max_reads`, default `2`, `< 6000` chars, no stacktrace) and restores full `high`/`xhigh` effort **before** synthesis/editing; protects prompt-cache breakpoints on cache-sensitive models — **Claude, Gemini, and MAI-Code** (`step_pacing_protect_claude_cache: true`); uses constant System-2 context notes with no variable floats.
   - **Warm-Cache Hysteresis + `task_shift` Continuity (`warm_cache_hysteresis_enabled`, default `true`)**: preserves the warm root model on large contexts (`>= 24k` tokens, `< 270s`) AND on mid-size warm follow-ups (`>= 12k` tokens when `task_shift < 0.35`, "switch only when it pays"), while **always allowing upward precision escalations** and never trapping future turns in slow `xhigh`.
   - **Live Model Health Circuit-Breaker (`health_tracker_enabled`, default `true`)**: tracks per-`(provider, model)` failures across `llm_execution`, `delegation`, and `critique_gate`. Entitlement errors (`400/403/404/422`) open a 15-minute cooldown immediately; transient errors (`429/5xx/timeout`) open exponential cooldowns (`60s..300s`) after 2 consecutive failures with automatic half-open probes. Degraded peers/specialists are skipped proactively and every `skipped_model` + `fallback_reason` is persisted to `ledger.db`.
   - **`xhigh` Recovery Decay (`xhigh_recovery_successes`, default `2`)**: after an automatic `error_streak_override` escalates a turn to `xhigh`, relaxes effort back to System-2 `high` once consecutive clean tool calls confirm recovery — cutting long tail latency without ever decaying explicit `trismegistus_escalate` / `forced_s2` escalations.
   - **Generation-Matched Copilot Peers**: pairs Claude 5.5 (`claude-opus-5.5`, `claude-sonnet-5.5`) with `claude-haiku-5.5` for fast System-1 turns while preserving `claude-haiku-4.5` compatibility for Claude 4.x sessions.
   - Robust tool-error detection in `post_tool_call` never misclassifies file contents containing `"error":` from `read_file`/`search_files` or transient external web lookup failures (`web_search`/`web_extract`) as model/tool reasoning errors.
3. **Opt-In Cross-Family Read-Only Critique Gate (`critique.py`)**:
   - Disabled by default (`critique_gate_enabled: false`) for explicit opt-in and privacy transparency.
   - On long, verifiable System-2 coding turns with modified files (`changed_paths >= 2`, `steps >= 3`, or `needs_plan >= 0.75`), runs **one** bounded read-only review via Hermes's host-owned `ctx.llm.complete_structured` on a **different model family** than the root (`trismegistus_critic_openai` / `gpt-5.4` for Claude roots; `trismegistus_critic_claude` / `claude-sonnet-5.5` for OpenAI/Gemini roots).
   - **Never changes the root model or invalidates its KV-cache**: only injects a `continue` nudge into the root model when the critic reports `verdict == "revise"` AND `severity == "blocking"` with concrete findings. Minor nitpicks are ignored; timeouts/errors fail open cleanly.
4. **Empirical Risk-Aware Calibration, Closed-Loop Guard & Under-Provisioning Audit (`calibration.py` / `ledger.py`)**:
   - Per-backend empirical 2D grid calibration (`python3 benchmarks/run_heldout.py --calibrate --target-alpha 0.02 --apply-calibration`) uses full-precision scores and symmetric `0.005` boundary margins to pick `(confidence_threshold, trap_risk_threshold)` stored in `<HERMES_HOME>/plugin-data/trismegistus/calibration.json`.
   - Reactive closed-loop monitoring tracks explicit failure proxies over a sliding window of the last 50 **active-mode** turns (`false_s1_err_streak`, `false_s1_escalated`, `false_s1_verify_failed`), tightening thresholds relative to the base floor while exceeding `closed_loop_target_alpha` (default `0.03`).
   - `/trismegistus policy` surfaces an under-provisioning breakdown (`false_s1_*`, `error_streak_override`, and blocking critiques grouped by `rule_id`) to guide rule and dataset refinements.
5. **KV-Cache Telemetry, Provider Adapters & End-to-End Evaluation (`providers_adapter.py` / `benchmarks/`)**:
   - Records real `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens`, `cache_hit_rate`, `policy_version`, `rule_id`, `skipped_model`, `fallback_reason`, and `critique_*` metrics in `ledger.db` (auto-migrating `v0.3.x` ledgers cleanly in place).
   - Ships de-biased `benchmarks/heldout_300.jsonl` (300 independent turns) and `benchmarks/run_e2e_eval.py` comparing `baseline_s2`, `effort_only`, and `tier_and_effort` on `pass@1`, wall-clock latency, and KV-cache hit rate.
6. **Hermes 0.23.x+ Manifest Compatibility (`plugin.yaml`)**:
   - Uses the documented unversioned/v1 `plugin.yaml` envelope with zero private-import warnings and full `config_schema` / `capabilities` validation.

---

## Installation & Safe Shadow Rollout

```bash
# Install from GitHub into your active Hermes profile
hermes plugins install jrcruciani/trismegistus --enable

# Configure your Microsoft Foundry endpoint & API key (saved to .env, never config.yaml)
hermes plugins config trismegistus
```

Start in **`shadow` mode** (the default) and validate calibration with the 300-turn held-out benchmark before enabling active modulation:

```bash
hermes config set plugins.entries.trismegistus.settings.backend foundry_systemone
hermes config set plugins.entries.trismegistus.settings.foundry_endpoint "https://<your-resource>.services.ai.azure.com"
hermes config set plugins.entries.trismegistus.settings.foundry_deployment "microsoft-decision-1.1"
hermes config set plugins.entries.trismegistus.settings.mode shadow

# Run the 300-turn held-out shadow benchmark (~$0.007 total on Foundry) and generate calibrated thresholds
python3 benchmarks/run_heldout.py --backend foundry_systemone --pacing-ms 550 --calibrate --target-alpha 0.02 --apply-calibration --output benchmarks/results/foundry_heldout_300.json
```

> **Microsoft Foundry deployment notes (important for zero `429` / `401` errors):**
> - Set `Microsoft-Decision-1.1` deployment `sku.capacity` to at least **`20`–`100`** (`20K–100K TPM` on `GlobalStandard`, pay-as-you-go with no fixed reservation cost). Leaving `capacity=1` caps the deployment at **`1 RPM / 1K TPM`**, causing `HTTP 429` bursts whenever two user turns arrive within 60 seconds or during benchmarking.
> - If authenticating with Entra ID bearer JWTs refreshed via `az account get-access-token`, schedule the refresh job every **`5` minutes (`*/5 * * * *`)** rather than every 30 minutes — MSAL reuses its cached token until `<5 min` remain before expiry, so a 30-minute cron can leave 15–25 minute expired-token windows.

---

## Verified Live Benchmark (`Microsoft-Decision-1.1` on Microsoft Foundry)

Measured live on `benchmarks/heldout_300.jsonl` (`300/300` OK, `0` errors, `GlobalStandard capacity=100` in `swedencentral`, `shadow` mode, `0` mutations; full report in [`benchmarks/results/heldout_300_live_foundry.json`](benchmarks/results/heldout_300_live_foundry.json)). Observed rates and one-sided 95% Clopper–Pearson upper bounds are reported separately (in-sample grid calibration is descriptive, not a formal out-of-sample guarantee):

| Metric | Default (`0.82 / 0.50`) | Calibrated (`0.8993 / 0.4747`, `rounding_epsilon=5e-5`) |
|---|---|---|
| Overall effective accuracy (`300` turns) | **`98.67%`** (`296/300`) | `100.0%` in-sample / **`99.0%`** (random 5-fold) / **`99.33%`** (stratified 5-fold) |
| `s1` recall (`100` simple turns) | **`100.0%`** (`100/100`) | **`100.0%`** (`100/100` in-sample, worst-case `±5e-5`, and both 5-fold CVs) |
| `s2` recall (`100` complex turns) | **`100.0%`** (`100/100`) | **`100.0%`** (`100/100`) |
| `ambiguous_trap` caught (`100` traps) | **`96.0%`** (`96/100`) | `100.0%` in-sample (`±5e-5`) / **`97.0%`** random 5-fold / **`98.0%`** stratified 5-fold |
| `false_fast_route_rate` (`200` must-S2) | `2.00%` (`4/200`) | `0.00%` in-sample (`±5e-5`); OOS: **`1.50%`** (`3/200`, CP95 `<= 3.83%`) random / **`1.00%`** (`2/200`, CP95 `<= 3.11%`) stratified |
| Warm Keep-Alive latency (`p50` / `p95` / `p99`) | **`108.2 ms` / `136.4 ms` / `157.4 ms`** | *(same)* |
| Total Foundry cost (`300` turns, `160,471` input tokens) | **`$0.00674`** (~`$0.000022`/turn) | *(same)* |

---

## Operating Modes

| Mode | What it mutates / activates | KV Prompt Cache | Best for |
|---|---|---|---|
| `shadow` *(default)* | Nothing — records System-1 verdicts, trap scores & latencies (`fast_path`, `step_pacing`, S2 context note, and `verify_gate` stay inactive) | 100% untouched | Auditing calibration & error rates before rollout |
| `effort_only` | Keeps active model unchanged; modulates `minimal..xhigh` effort, activates `fast_path` (S2), intra-turn `step_pacing`, constant System-2 context note (`pre_llm_call`), and optional `verify_gate` (`verify_gate_enabled`, may add extra decision calls) | Preserves model & prefix layout (effort changes lose prompt cache for that turn; mid-turn pacing is disabled on Claude/Gemini/MAI-Code) | **Highest precision + faster multi-step loops** once Foundry error rate < 1% |
| `tier_and_effort` | Everything in `effort_only` plus wire-compatible Copilot model swaps (`claude-haiku-5.5` ↔ `claude-opus-5.5`/`claude-sonnet-5.5`, `claude-haiku-4.5` ↔ Claude 4.x, `gpt-5.4-mini` ↔ `gpt-5.4`) | Preserves warm large-context KV-cache via turn-entry hysteresis (`>=24k` tokens, `<270s`) | **Maximum wall-clock speedup on cold/short System-1 turns** without sacrificing warm-session TTFT or System-2 precision |

---

## Slash Commands & Tools

- `/trismegistus status` — Active mode, policy version, backend/failover status, turn-deduplicated S1 / S2 / Fast-path / Trap-guarded / Health-skip / Critique counts, p50/p95 triage latency, KV-cache hit rate, reasoning tokens, error rate, and false-S1 signals.
- `/trismegistus stats` / `/trismegistus last` — Recent unique turns with `rule_id`, step counts, `step_paced`/`wire_guard`/`fast_path`/`skip`/`critique` flags, outcome tags, confidence, `trap_risk`, triage latency (ms), and applied model/effort.
- `/trismegistus policy` — Active declarative routing policy version/source, fired `rule_id` distribution, and under-provisioning audit (`false_s1_*`, `error_streak_override`, blocking critiques).
- `/trismegistus health` — Live per-model circuit-breaker states (`closed` / `open` / `half_open`, cooldown remaining) and historical `skipped_model` / `fallback_reason` counters from `ledger.db`.
- `/trismegistus outcomes` — Closed-loop false-S1 signal breakdown (`false_s1_err_streak`, `false_s1_escalated`, `false_s1_verify_failed`) and under-provisioning summary.
- `/trismegistus calibrate` — Inspect the active backend's saved empirical risk-aware calibration profile.
- `/trismegistus mode <shadow|effort_only|tier_and_effort>` — Switch operating mode live.
- `/trismegistus escalate` — Arm the next turn for System 2 (`xhigh` effort).
- Tool `trismegistus_decide` — Query `Microsoft-Decision-1.1` (or local backend) directly with `noul`, `choice`, or `score` questions.
- Tool `trismegistus_escalate` — Self-escalate mid-turn to System 2 (`xhigh` effort) and record a closed-loop signal if the turn started in System 1.

---

## Privacy & Security Disclosure (Hermes Plugin Catalog Rule 13)

- **Network calls**:
  - When `backend` is `foundry_systemone` (and `TRISMEGISTUS_FOUNDRY_API_KEY` + `foundry_endpoint` are configured), Trismegistus sends a force-redacted head+tail excerpt of the current user turn (`max_excerpt_chars`, default 4,000 chars), an 800-char redacted recent-turn conversation digest (`recent_turns`, up to 6 non-system messages), and bounded image attachments (enabled by default via `multimodal_triage_enabled: true`; up to 4 HTTPS URLs or `<=250 KB` data URLs, stripped automatically on failover to text-only backends) over a verified TLS 1.3 connection (`KeepAliveHttpPool`, no cross-origin redirect forwarding) to `<foundry_endpoint>/providers/microsoft/v1/systemone` once per user turn (`shadow` mode included) — or, on failover when `secondary_systemone_endpoint` is explicitly configured, to that secondary `Microsoft-Decision-1.1` endpoint (OpenRouter, Vercel AI Gateway, or secondary Foundry) — plus redacted tool arguments / changed file paths when `tool_gate_enabled` or `verify_gate_enabled` run in active modes.
  - When `critique_gate_enabled: true` (opt-in, **off by default**) on long System-2 coding turns in active modes, Trismegistus sends a force-redacted payload (`changed_paths`, `<=2,000` char user excerpt, `<=3,000` char agent draft response, and optional `<=12 KB` force-redacted `git diff` excerpt when `critique_include_git_diff: true`) to the user's host-owned auxiliary critic slot (`auxiliary.trismegistus_critic_openai`, `auxiliary.trismegistus_critic_claude`, or `auxiliary.trismegistus_critic`) via Hermes's `ctx.llm.complete_structured`.
  - With `local_systemone` or `local_logits`, decision requests go only to your configured `local_endpoint`. With `hermes_aux`, decision calls route through Hermes's host-owned `ctx.llm` on `auxiliary.trismegistus_decider`.
- **Secret handling**: Secrets (`TRISMEGISTUS_FOUNDRY_API_KEY`, `TRISMEGISTUS_SECONDARY_API_KEY`, `TRISMEGISTUS_LOCAL_API_KEY`) are read exclusively via Hermes's public `agent.secret_scope.get_secret` API (per request and on `401` retry), never from raw credential files or internal scope-mutation helpers, and all outbound text (including optional `git diff` excerpts in `critique_gate`) is scrubbed with `agent.redact.redact_sensitive_text(..., force=True)`.
- **Local storage**: Writes non-message telemetry metrics (timestamps, `turn_id`, `step_index`, tier, effort, confidence, `trap_risk`, `task_shift_prob`, `policy_version`, `rule_id`, `skipped_model`, `fallback_reason`, `critique_verdict`, latencies, token/cache counters, model IDs — never prompt text) to `<HERMES_HOME>/plugin-data/trismegistus/ledger.db` and optional per-backend calibrated threshold profiles to `<HERMES_HOME>/plugin-data/trismegistus/calibration.json`.
- **No core overrides**: Uses only documented Hermes public plugin APIs; compatible with `plugins.isolation: host`.

---

## Development & Validation

```bash
python3 tests/run_tests.py
hermes plugins validate .
hermes plugins doctor . --ci
python3 benchmarks/run_heldout.py --backend offline_wire_harness --calibrate
python3 benchmarks/run_e2e_eval.py --mode offline_sim
```

## License

MIT
