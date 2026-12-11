# Changelog

## v1.1.0

### Fixed
- **Inline `@image:` Attachment Detection & Unforwarded-Image Blind Guard (`triage.py`, `policy.py`)**:
  - `_extract_user_state()` now detects inline `@image:<path-or-url>` attachment markers emitted by desktop/CLI prompts in addition to structured multimodal content blocks (`image_url`/`image`/`input_image`), forwarding safe bounded `https://` targets while never reading local filesystem paths.
  - `fp.multimodal_blind_guard` now measures accompanying user prose length excluding `@image:` path markers (`text_without_image_markers_len`) so long local cache paths never push short prompts past `max_text_chars`.
  - Both `fp.multimodal_blind_guard` and `gate.multimodal_blind_veto` now treat unforwarded local images (`has_images=True` with no forwardable `image_refs`) as non-inspectable by remote decision backends, preventing blind System-1 downgrades even when `supports_multimodal=True`.

### Changed
- Bumped package, manifest, skill, and bundled policy (`policies/default_v1.json`) to `1.1.0`.

## v1.0.0

### Added
- **Versioned Declarative Routing Policies (`policy.py`, `policies/default_v1.json`)**:
  - Extracted fast-path rules, precision gates, effort thresholds, warm-cache continuity cutoffs, and critique-gate triggers into validated JSON policy data (`policy_path` config or `<HERMES_HOME>/plugin-data/trismegistus/policy.json`, failing open to the bundled default on error).
  - Every turn now records `(policy_version, rule_id)` in `TriageVerdict` and `ledger.db`.
  - Added `--policy` flag to `benchmarks/run_heldout.py` for A/B replay comparisons and `/trismegistus policy` with an under-provisioning audit (`false_s1_*`, `error_streak_override`, and blocking critiques by `rule_id`).
- **5th Triage Dimension (`task_shift`) for Cache-Aware Continuity**:
  - Added `task_shift` (`noul`) to `TURN_QUESTIONS` in the same zero-generation `Microsoft-Decision-1.1` forward pass.
  - Retains the warm root model on mid-size warm follow-ups (`>= 12k` tokens, `< 270s`, `task_shift < 0.35`) without ever blocking upward System-2 escalations.
- **Live Model Health Circuit-Breaker & Observable Fallbacks (`health.py`)**:
  - Tracks per-`(provider, model)` failures across `llm_execution`, `delegation`, and `critique_gate` (immediate 15m cooldown on entitlement `400/403/404/422`; exponential `60s..300s` cooldown with half-open probes after 2 consecutive `429/5xx/timeout` failures).
  - Proactively skips degraded peers/specialists, records `skipped_model` + `fallback_reason` in `ledger.db`, and exposes `/trismegistus health`.
- **Opt-In Cross-Family Read-Only Critique Gate (`critique.py`)**:
  - Registered host-owned auxiliary slots `trismegistus_critic_openai` (`gpt-5.4`), `trismegistus_critic_claude` (`claude-sonnet-5.5`), and `trismegistus_critic` via Hermes Public Plugin API (`ctx.register_auxiliary_task` / `ctx.llm.complete_structured`).
  - Runs strictly one-shot on long, verifiable System-2 coding turns with modified files when `critique_gate_enabled: true` (default `false`), preserving the root model and its prompt KV-cache, redacting all outbound excerpts/diffs, and nudging revision only on concrete `blocking` findings.
- **Single Source of Truth for Versioning (`_version.py`)**:
  - Unified `__version__`, `plugin.yaml`, `compat.user_agent()`, and `/trismegistus status` banner (`1.0.0`), fixing prior `0.3.4` version drift.

### Changed
- `LocalLogitsBackend` concurrent worker cap raised from 4 to 6 so all 5 triage questions evaluate in a single parallel wave.
- `ledger.db` auto-migrates legacy `v0.3.x` tables in place with backward-compatible read-only auditing.
- Updated package metadata (`plugin.yaml` author and `LICENSE`) to `J.R. Cruciani`.
