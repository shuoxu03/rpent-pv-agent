"""Zero-dependency Process Verifier client + Dual-Frame Hysteresis Early-Stop Gate.

Communicates with `robometer_service.py` over HTTP and maintains per-skill progress
history, 4-class failure diagnosis, retry budgets, and Human-Takeover Escalation.
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from typing import Any

import numpy as np
from PIL import Image

from skill_api.protocol import FailureCode, SafetyBudget, VerifierAssessment


def encode_rgb_jpeg_b64(frame: np.ndarray, size: tuple[int, int] = (256, 256)) -> str:
    arr = np.asarray(frame)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGB")
    if size:
        img = img.resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class ProcessVerifierClient:
    """HTTP client to the Robometer-4B Process Verifier service."""

    def __init__(self, base_url: str | None, timeout_s: float = 15.0):
        self.base_url = base_url.rstrip("/") if base_url else None
        self.timeout_s = timeout_s

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def health(self) -> bool:
        if not self.base_url:
            return False
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=3.0) as r:
                return r.status == 200
        except Exception:
            return False

    def score_frames(
        self,
        instruction: str,
        frames: list[np.ndarray],
        diagnostics: dict[str, Any] | None = None,
        max_frames: int = 8,
    ) -> dict[str, Any]:
        if not self.base_url or not frames:
            return {
                "progress": 0.0,
                "success_prob": 0.0,
                "failure_code": FailureCode.NONE.value,
                "confidence": 0.0,
                "latency_ms": 0.0,
            }
        # Uniformly subsample up to `max_frames` to bound latency
        if len(frames) > max_frames:
            idxs = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
            sampled = [frames[i] for i in idxs]
        else:
            sampled = frames
        payload = {
            "instruction": instruction,
            "frames_b64": [encode_rgb_jpeg_b64(f) for f in sampled],
            "diagnostics": diagnostics or {},
        }
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{self.base_url}/verify",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            data["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return data
        except Exception as exc:
            return {
                "progress": 0.0,
                "success_prob": 0.0,
                "failure_code": FailureCode.NONE.value,
                "confidence": 0.0,
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }


def diagnose_failure_from_signals(
    *,
    skill_name: str,
    progress_trace: list[float],
    diagnostics: dict[str, Any],
    verifier_code: str | None = None,
) -> tuple[FailureCode, str]:
    """3-Rule physical/visual failure diagnosis (zero learned classification head).

    Rule 1 (GRIPPER_SLIP_OR_NO_LIFT): Robot descended and closed gripper, but failed to hold/lift.
    Rule 2 (SAM3_GROUNDING_MISS):     SAM3 found no valid mask, or EEF missed segmented target / never descended.
    Rule 3 (PROGRESS_STALL):          Robometer progress plateaued / timed out without terminal completion.
    """
    descent_done = bool(diagnostics.get("descent_done", False))
    post_min_ascent = float(diagnostics.get("post_min_ascent_m", 0.0))
    final_grip = float(diagnostics.get("final_gripper_opening", 0.08))
    min_grip = float(diagnostics.get("min_gripper_opening", 0.08))
    sam3_found = diagnostics.get("last_sam3_found", None)
    sam3_xy_dist = diagnostics.get("eef_to_sam3_xy_dist_m", None)
    max_p = max(progress_trace) if progress_trace else 0.0
    final_p = progress_trace[-1] if progress_trace else 0.0

    # Rule 1: Gripper / lift proprioception failure (descended + closed, yet failed lift or slipped)
    if skill_name in ("pick", "pi0_pick"):
        if descent_done and min_grip < 0.06 and (post_min_ascent < 0.04 or final_grip > 0.065):
            return FailureCode.GRIPPER_SLIP_OR_NO_LIFT, (
                f"Rule[Gripper/Lift]: descended and closed (min_grip={min_grip:.3f}m), "
                f"but post_min_ascent={post_min_ascent:.3f}m / final_grip={final_grip:.3f}m. "
                "Re-stage closer above object center and retry pick."
            )

    # Rule 2: SAM3 mask missing or large EEF-to-SAM3 target offset / no committed approach
    if sam3_found is False:
        return FailureCode.SAM3_GROUNDING_MISS, (
            "Rule[SAM3 Mask]: latest SAM3 segmentation found no valid mask. "
            "Re-observe via view_env_state and refine text prompt or switch camera/point prompt."
        )
    if sam3_xy_dist is not None and float(sam3_xy_dist) > 0.22 and max_p < 0.50:
        return FailureCode.SAM3_GROUNDING_MISS, (
            f"Rule[SAM3 Position]: EEF stayed {float(sam3_xy_dist):.3f}m away from SAM3 target xy "
            f"(max_progress={max_p:.2f}). Re-check SAM3 mask overlay and move_to target xy before acting."
        )
    if skill_name in ("pick", "pi0_pick") and not descent_done and max_p < 0.25:
        return FailureCode.SAM3_GROUNDING_MISS, (
            f"Rule[SAM3/Approach]: never committed grasp descent (descent_m={diagnostics.get('descent_m', 0):.3f}m, "
            f"max_progress={max_p:.2f}). Re-localize target with SAM3 and stage closer above it."
        )

    # Rule 3: Robometer progress stall / timeout
    if len(progress_trace) >= 2:
        return FailureCode.PROGRESS_STALL, (
            f"Rule[Progress Stall]: Robometer progress stalled ({progress_trace[0]:.2f} -> {final_p:.2f}, "
            f"peak={max_p:.2f}). Inspect current scene state and adjust subgoal/staging offset before retrying."
        )

    return FailureCode.PROGRESS_STALL, (
        f"Rule[Progress Stall]: low/flat progress ({max_p:.2f}); re-observe and adjust subgoal plan."
    )


class EarlyStopAndEscalationGate:
    """Stateful dual-frame hysteresis early-stop and human-takeover escalation gate."""

    def __init__(self, budget: SafetyBudget):
        self.budget = budget
        self.consecutive_stalls: int = 0
        self.progress_history: list[float] = []
        self.consecutive_skill_failures: dict[str, int] = {}

    def reset_skill(self) -> None:
        self.consecutive_stalls = 0
        self.progress_history = []

    def update_chunk(
        self,
        *,
        chunk_idx: int,
        elapsed_s: float,
        progress: float,
        success_prob: float,
        verifier_code: str | None = None,
        confidence: float = 1.0,
        skill_name: str = "pick",
        diagnostics: dict[str, Any] | None = None,
        min_chunks_before_stop: int = 4,
    ) -> VerifierAssessment:
        prev = self.progress_history[-1] if self.progress_history else 0.0
        delta = float(progress - prev)
        self.progress_history.append(float(progress))

        # Check hard timeout first
        if elapsed_s >= self.budget.timeout_s:
            return VerifierAssessment(
                progress=progress,
                delta_progress=delta,
                success_prob=success_prob,
                failure_code=FailureCode.TIMEOUT_STALL,
                confidence=confidence,
                should_early_stop=True,
                should_escalate_human=False,
                reason=f"Hard timeout reached ({elapsed_s:.1f}s >= {self.budget.timeout_s:.1f}s).",
            )

        # Dual-frame hysteresis stall detection (only after warmup chunks)
        if chunk_idx >= min_chunks_before_stop and delta < self.budget.stall_delta and progress < self.budget.min_progress_for_success:
            self.consecutive_stalls += 1
        else:
            self.consecutive_stalls = 0

        should_stop = self.consecutive_stalls >= self.budget.stall_patience
        code = FailureCode.NONE
        reason = "progressing"
        if should_stop:
            code, reason = diagnose_failure_from_signals(
                skill_name=skill_name,
                progress_trace=self.progress_history,
                diagnostics=diagnostics or {},
                verifier_code=verifier_code,
            )
            reason = f"Early-stopped at chunk {chunk_idx}: {reason}"

        return VerifierAssessment(
            progress=float(progress),
            delta_progress=delta,
            success_prob=float(success_prob),
            failure_code=code,
            confidence=float(confidence),
            should_early_stop=should_stop,
            should_escalate_human=False,
            reason=reason,
        )

    def record_skill_outcome(self, skill_key: str, success: bool) -> bool:
        """Return True when repeated failures warrant Human-Takeover Escalation."""
        if success:
            self.consecutive_skill_failures[skill_key] = 0
            return False
        cnt = self.consecutive_skill_failures.get(skill_key, 0) + 1
        self.consecutive_skill_failures[skill_key] = cnt
        return cnt >= self.budget.max_retries_before_escalate
