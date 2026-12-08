"""Unified Robot Skill API protocol, failure taxonomy, and Teaching Episode schema.

Covers JD #2 (observe-plan-act-verify-recover), #3 (unified Skill API across VLA/ACT/DP),
#4 (observation-based success judgment & failure diagnosis), #6 (Runtime/trace/Teaching Episode),
and #7 (timeout, retry, human takeover escalation).
"""
from __future__ import annotations

import enum
import time
from dataclasses import asdict, dataclass, field
from typing import Any


class FailureCode(str, enum.Enum):
    """3-Rule physical/visual failure taxonomy (zero learned classifier head)."""
    NONE = "none"
    PROGRESS_STALL = "progress_stall"
    GRIPPER_SLIP_OR_NO_LIFT = "gripper_slip_or_no_lift"
    SAM3_GROUNDING_MISS = "sam3_grounding_miss"
    INFRA_ERROR = "infra_error"
    # Legacy aliases for backward compatibility
    TARGET_MISBIND = "sam3_grounding_miss"
    GRASP_SLIP = "gripper_slip_or_no_lift"
    PLACEMENT_OFFSET = "progress_stall"
    TIMEOUT_STALL = "progress_stall"


@dataclass
class SafetyBudget:
    max_chunks: int = 24
    timeout_s: float = 90.0
    stall_delta: float = 0.02
    stall_patience: int = 2
    max_retries_before_escalate: int = 2
    min_progress_for_success: float = 0.85


@dataclass
class SkillRequest:
    skill_name: str               # "pick" | "contact" | "move_to" | "release"
    policy_backend: str           # "pi05" | "dp_act" | "openvla_oft" | "scripted"
    instruction: str
    params: dict[str, Any] = field(default_factory=dict)
    budget: SafetyBudget = field(default_factory=SafetyBudget)
    attempt_idx: int = 1


@dataclass
class VerifierAssessment:
    progress: float               # Dense progress score in [0, 1]
    delta_progress: float         # Change since previous verification check
    success_prob: float           # Calibrated success probability in [0, 1]
    failure_code: FailureCode = FailureCode.NONE
    confidence: float = 1.0
    should_early_stop: bool = False
    should_escalate_human: bool = False
    reason: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failure_code"] = self.failure_code.value
        return d


@dataclass
class SkillReceipt:
    """Trusted environment + verifier receipt returned to the Planner after every skill call."""
    skill_name: str
    policy_backend: str
    instruction: str
    success: bool
    terminated: bool
    truncated: bool
    early_stopped: bool
    escalated_human: bool
    chunks_used: int
    max_chunks: int
    elapsed_s: float
    failure_code: FailureCode = FailureCode.NONE
    progress_trace: list[float] = field(default_factory=list)
    final_progress: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)
    verifier_summary: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failure_code"] = self.failure_code.value
        return d


@dataclass
class TeachingEpisodeRecord:
    """Structured interaction & demonstration record for replay, auditing, and post-training."""
    episode_id: str
    suite: str
    task_id: int
    seed: int
    instruction: str
    policy_backend: str
    harness_variant: str
    solved: bool
    recovered_after_failure: bool
    escalated_to_human: bool
    total_elapsed_s: float
    total_turns: int
    total_skill_calls: int
    early_stop_count: int
    input_tokens: int
    output_tokens: int
    max_progress: float
    failure_codes_seen: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    human_correction: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
