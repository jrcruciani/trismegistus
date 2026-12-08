"""Typed contracts for System-1 questions, calibrated answers, and Trismegistus stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import uuid

QuestionType = Literal["noul", "choice", "score"]
CognitiveTier = Literal["system1", "system2"]
EffortLevel = Literal["minimal", "low", "medium", "high", "xhigh", "max"]
TurnOutcome = Literal[
    "clean",
    "false_s1_err_streak",
    "false_s1_escalated",
    "false_s1_verify_failed",
    "s2_fast_simple",
]

# 5-level precision effort scale mapped onto score indices 0..4
EFFORT_LADDER: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh")


@dataclass(frozen=True)
class DecisionQuestion:
    """One typed System-1 question compatible with `/v1/systemone` (Microsoft-Decision-1.1)."""

    type: QuestionType
    instructions: str
    criteria: dict[str, str] | list[str] | None = None

    def to_wire(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.type,
            "instructions": self.instructions,
        }
        if self.criteria is not None:
            payload["criteria"] = self.criteria
        return payload

    @staticmethod
    def noul(
        instructions: str,
        *,
        when_true: str | None = None,
        when_false: str | None = None,
    ) -> "DecisionQuestion":
        criteria: dict[str, str] = {}
        if when_true:
            criteria["true"] = when_true
        if when_false:
            criteria["false"] = when_false
        return DecisionQuestion(
            type="noul",
            instructions=instructions,
            criteria=criteria or None,
        )

    @staticmethod
    def choice(instructions: str, options: dict[str, str]) -> "DecisionQuestion":
        if len(options) < 2:
            raise ValueError("choice questions require at least two options")
        return DecisionQuestion(
            type="choice",
            instructions=instructions,
            criteria=dict(options),
        )

    @staticmethod
    def score(instructions: str, levels: list[str] | tuple[str, ...]) -> "DecisionQuestion":
        if len(levels) < 2:
            raise ValueError("score questions require at least two ordered levels")
        return DecisionQuestion(
            type="score",
            instructions=instructions,
            criteria=list(levels),
        )


@dataclass(frozen=True)
class DecisionAnswer:
    """Normalized answer for one `noul`, `choice`, or `score` question."""

    type: QuestionType
    choice: str | None = None
    score: float | None = None
    noul: float | None = None
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)

    @property
    def top_probability(self) -> float:
        if self.probabilities:
            return max(self.probabilities.values())
        if self.type == "noul" and self.noul is not None:
            p = max(0.0, min(1.0, float(self.noul)))
            return max(p, 1.0 - p)
        if self.confidence is not None:
            return max(0.0, min(1.0, float(self.confidence)))
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type, "top_probability": round(self.top_probability, 4)}
        if self.choice is not None:
            out["choice"] = self.choice
        if self.score is not None:
            out["score"] = round(self.score, 4)
        if self.noul is not None:
            out["noul"] = round(self.noul, 4)
        if self.confidence is not None:
            out["confidence"] = round(self.confidence, 4)
        if self.probabilities:
            out["probabilities"] = {k: round(v, 4) for k, v in self.probabilities.items()}
        return out


@dataclass(frozen=True)
class DecisionBatchResult:
    """Result of evaluating one or more System-1 questions on a single state."""

    backend: str
    model: str
    answers: dict[str, DecisionAnswer]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    cached: bool = False
    failover_used: bool = False
    supports_multimodal: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.answers)


@dataclass
class TriageVerdict:
    """Stage 1 output: calibrated System-1 / System-2 verdict for a conversation turn."""

    session_id: str
    raw_tier: CognitiveTier
    effective_tier: CognitiveTier
    effort_score: float
    effective_effort: str
    confidence: float
    abstained: bool
    sticky_override: bool
    error_streak_override: bool
    needs_plan_prob: float
    backend: str
    decision_model: str
    decision_latency_ms: float
    decision_input_tokens: int = 0
    trap_risk_prob: float = 0.0
    trap_blocked: bool = False
    step_paced: bool = False
    error: str | None = None
    applied_model: str = ""
    applied_effort: str = ""
    wire_guarded: bool = False
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    recorded_steps: int = 0
    cached: bool = False
    fast_pathed: bool = False
    fast_path_reason: str = ""
    multimodal: bool = False
    failover_used: bool = False
    initial_effective_tier: CognitiveTier = "system2"
    turn_outcome: TurnOutcome = "clean"
    calibration_source: str = "config"
    applied_conf_threshold: float = 0.82
    applied_trap_threshold: float = 0.50
    explicit_escalation: bool = False
    cache_held: bool = False
    xhigh_decayed: bool = False
    policy_version: str = ""
    rule_id: str = ""
    task_shift_prob: float = 0.5
    skipped_model: str = ""
    fallback_reason: str = ""
    critique_verdict: str = ""
    critique_model: str = ""
    critique_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.initial_effective_tier:
            self.initial_effective_tier = self.effective_tier

    def summary_tag(self) -> str:
        flags: list[str] = []
        if self.rule_id:
            flags.append(f"rule:{self.rule_id}")
        if self.fast_pathed:
            flags.append(f"fast_path:{self.fast_path_reason or 's2'}")
        if self.multimodal:
            flags.append("multimodal")
        if self.abstained:
            flags.append("abstained->s2")
        if self.trap_blocked:
            flags.append("trap_guard->s2")
        if self.step_paced:
            flags.append("step_paced")
        if self.cache_held:
            flags.append("cache_hold")
        if self.xhigh_decayed:
            flags.append("xhigh_decayed")
        if self.sticky_override:
            flags.append("sticky->s2")
        if self.error_streak_override:
            flags.append("err_streak->s2")
        if self.wire_guarded:
            flags.append("wire_guard")
        if self.skipped_model:
            flags.append(f"health_skip:{self.skipped_model}")
        if self.critique_verdict:
            flags.append(f"critique:{self.critique_verdict}")
        if self.cached:
            flags.append("cached")
        if self.failover_used:
            flags.append("failover")
        if self.error:
            flags.append("fallback_err")
        suffix = f" [{'|'.join(flags)}]" if flags else ""
        return (
            f"tier={self.effective_tier} effort={self.effective_effort} "
            f"score={self.effort_score:.2f} trap={self.trap_risk_prob:.2f} "
            f"conf={self.confidence:.2f} triage_ms={self.decision_latency_ms:.0f}{suffix}"
        )
