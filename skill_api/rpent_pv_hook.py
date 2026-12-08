"""Non-invasive Process-Verified Early-Stop, Failure Diagnosis, Memory, and Runtime Hook for RPent-f70d720.

Activated via `rpent_pv_runner.py` when `RPENT_PV_ENABLE=1`.
Leaves official RPent-f70d720 baseline runs 100% untouched when disabled.
"""
from __future__ import annotations

import functools
import json
import os
import time
from pathlib import Path
from typing import Any

from skill_api.policy_router import HttpGenericPolicyClient, SkillPolicyRouter
from skill_api.protocol import FailureCode, SafetyBudget, SkillReceipt
from verifier.client import EarlyStopAndEscalationGate, ProcessVerifierClient, diagnose_failure_from_signals


def _read_memory_summary(memory_root: str, suite: str, task_id: int, max_chars: int = 1600) -> str:
    """Load concise TSM/GM recovery rules from RPent-memory (bounded <512 tokens)."""
    root = Path(memory_root)
    if not root.exists():
        return ""
    snippets: list[str] = []
    # Global memory summary
    for gm in sorted(root.rglob("MEMORY.md")):
        txt = gm.read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            snippets.append(f"[Global Memory ({gm.parent.name})]\n{txt[:900]}")
            break
    # Task-specific memory hints (match suite short name + task id)
    short_suite = suite.replace("libero_", "")
    patterns = [f"*{short_suite}*t{task_id}*.json", f"*{suite}*task_{task_id:02d}*.json"]
    for pat in patterns:
        for fp in sorted(root.rglob(pat))[:1]:
            txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if txt:
                snippets.append(f"[Task Memory ({fp.name})]\n{txt[:600]}")
    combined = "\n\n".join(snippets)
    return combined[:max_chars]


def install_rpent_pv_hooks(
    *,
    verifier_url: str | None = None,
    early_stop: bool = True,
    stall_delta: float = 0.02,
    stall_patience: int = 2,
    max_retries_before_escalate: int = 2,
    disable_replan: bool = False,
    skill_policy: str = "pi05",
    alt_vla_url: str = "",
    memory_mode: str = "compact",
    memory_root: str = "",
) -> dict[str, Any]:
    """Patch `robots.libero.tools.LiberoPrimitives` and `robots.libero.toolkit.LiberoToolkit` in-process."""
    import robots.libero.tools as libero_tools

    verifier = ProcessVerifierClient(verifier_url)
    budget = SafetyBudget(
        stall_delta=stall_delta,
        stall_patience=stall_patience,
        max_retries_before_escalate=max_retries_before_escalate,
    )
    runtime_state: dict[str, Any] = {
        "verifier_enabled": verifier.enabled,
        "early_stop": early_stop,
        "disable_replan": disable_replan,
        "skill_policy": skill_policy,
        "memory_mode": memory_mode,
        "ep_t0": time.perf_counter(),
        "last_motion_t": time.perf_counter(),
        "consecutive_non_motion_turns": 0,
        "receipts": [],
        "episode_progress_trace": [],
        "events": [],
        "early_stop_count": 0,
        "any_pick_succeeded": False,
        "last_pick_elapsed_s": None,
        "episode_early_stopped": False,
        "escalated_human": False,
        "escalated_human_terminate": False,
        "escalation_summary": "",
        "max_progress": 0.0,
        "max_episode_progress": 0.0,
        "ema_episode_progress": 0.0,
        "failure_codes_seen": [],
        "first_failure_seen": False,
    }

    orig_init = libero_tools.LiberoPrimitives.__init__
    orig_segment = getattr(libero_tools.LiberoPrimitives, "segment", None)

    def patched_init(self, env, model, sam3_client, check_cancelled):
        orig_init(self, env, model, sam3_client, check_cancelled)
        router = SkillPolicyRouter(model, primary_name="pi05")
        if alt_vla_url:
            router.register("dp_act", HttpGenericPolicyClient(alt_vla_url, policy_name="dp_act"))
            if skill_policy in ("dp_act", "alt"):
                router.select("dp_act")
        self._skill_router = router
        self.model = router
        self._pv_gate = EarlyStopAndEscalationGate(budget)
        self._pv_skill_calls = 0
        self._pv_ep_t0 = time.perf_counter()
        runtime_state["ep_t0"] = self._pv_ep_t0
        runtime_state["last_motion_t"] = self._pv_ep_t0
        self._ep_consecutive_vla_fails = 0
        self._ep_failed_skill_progs: list[float] = []
        self._last_sam3_found: bool | None = None
        self._last_sam3_world_xyz: list[float] | None = None

    if orig_segment is not None:
        @functools.wraps(orig_segment)
        def patched_segment(self, *args, **kwargs):
            res = orig_segment(self, *args, **kwargs)
            if isinstance(res, dict):
                self._last_sam3_found = bool(res.get("found", False))
                xyz = res.get("world_xyz")
                if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
                    try:
                        self._last_sam3_world_xyz = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
                    except Exception:
                        self._last_sam3_world_xyz = None
                else:
                    self._last_sam3_world_xyz = None
            return res
    else:
        patched_segment = None

    def _sam3_xy_dist(self) -> float | None:
        xyz = getattr(self, "_last_sam3_world_xyz", None)
        eef = getattr(self, "_last_obs_eef_pos", None)
        if xyz is None or eef is None:
            return None
        try:
            dx = float(eef[0]) - float(xyz[0])
            dy = float(eef[1]) - float(xyz[1])
            return round((dx * dx + dy * dy) ** 0.5, 4)
        except Exception:
            return None

    def _run_verified_skill(
        self,
        *,
        skill_name: str,
        prompt: str,
        max_chunks: int,
        lift_thresh: float = 0.05,
        gripper_closed_thresh: float = 0.06,
        check_pick_criteria: bool = True,
    ) -> dict[str, Any]:
        # Ablation: w/o Replanning caps total VLA skill calls per episode to 1
        if disable_replan and self._pv_skill_calls >= 1:
            return {
                "name": skill_name,
                "instruction": prompt,
                "success": False,
                "terminated": self.env.terminated,
                "truncated": True,
                "failure_code": FailureCode.TIMEOUT_STALL.value,
                "reason": "Replanning disabled (ablation mode): maximum 1 skill execution reached.",
            }
        self._pv_skill_calls += 1
        self._pv_gate.reset_skill()

        t0 = time.perf_counter()
        start_frame_idx = self.recorded_frame_count()
        start_z = self._last_obs_eef_z
        peak_z = start_z
        min_z = start_z
        post_min_peak_z = start_z
        min_grip = self._last_obs_gripper
        last_grip = min_grip
        descent_done = False
        success = False
        early_stopped = False
        chunks_used = 0
        progress_trace: list[float] = []
        last_assessment_dict: dict[str, Any] = {}
        verify_every = 2  # Score every 2 action chunks (~20-32 env steps) for low latency

        for c in range(max_chunks):
            self._vlm_chunk(prompt)
            chunks_used = c + 1
            z = self._last_obs_eef_z
            grip = self._last_obs_gripper
            peak_z = max(peak_z, z)
            if z < min_z:
                min_z = z
                post_min_peak_z = z
            else:
                post_min_peak_z = max(post_min_peak_z, z)
            if (start_z - min_z) >= 0.10:
                descent_done = True
            min_grip = min(min_grip, grip)
            last_grip = grip

            if check_pick_criteria:
                ascended = (post_min_peak_z - min_z) >= lift_thresh
                closed = grip < gripper_closed_thresh
                if descent_done and ascended and closed:
                    success = True
                    break

            if self.env.terminated or self.env.truncated:
                success = bool(self.env.terminated)
                break

            # Online Process Verification + Dual-Frame Hysteresis Early-Stop
            if verifier.enabled and (chunks_used % verify_every == 0):
                clip = self.frame_slice(start_frame_idx)
                diag_now = {
                    "skill_name": skill_name,
                    "descent_done": descent_done,
                    "descent_m": round(start_z - min_z, 4),
                    "post_min_ascent_m": round(post_min_peak_z - min_z, 4),
                    "min_gripper_opening": round(min_grip, 4),
                    "final_gripper_opening": round(last_grip, 4),
                    "last_sam3_found": getattr(self, "_last_sam3_found", None),
                    "eef_to_sam3_xy_dist_m": _sam3_xy_dist(self),
                }
                v_out = verifier.score_frames(prompt, clip, diagnostics=diag_now)
                if v_out.get("error"):
                    continue
                prog = float(v_out.get("progress", 0.0))
                progress_trace.append(prog)
                runtime_state["max_progress"] = max(runtime_state["max_progress"], prog)
                assessment = self._pv_gate.update_chunk(
                    chunk_idx=chunks_used,
                    elapsed_s=time.perf_counter() - t0,
                    progress=prog,
                    success_prob=float(v_out.get("success_prob", 0.0)),
                    verifier_code=v_out.get("failure_code"),
                    confidence=float(v_out.get("confidence", 1.0)),
                    skill_name=skill_name,
                    diagnostics=diag_now,
                    min_chunks_before_stop=10,
                )
                last_assessment_dict = assessment.to_dict()
                if early_stop and assessment.should_early_stop:
                    early_stopped = True
                    runtime_state["early_stop_count"] += 1
                    break

        elapsed_s = round(time.perf_counter() - t0, 3)
        diagnostics = {
            "start_eef_z": round(start_z, 4),
            "peak_eef_z": round(peak_z, 4),
            "min_eef_z": round(min_z, 4),
            "post_min_peak_z": round(post_min_peak_z, 4),
            "descent_m": round(start_z - min_z, 4),
            "post_min_ascent_m": round(post_min_peak_z - min_z, 4),
            "descent_done": descent_done,
            "min_gripper_opening": round(min_grip, 4),
            "final_gripper_opening": round(last_grip, 4),
            "last_sam3_found": getattr(self, "_last_sam3_found", None),
            "eef_to_sam3_xy_dist_m": _sam3_xy_dist(self),
        }

        if success:
            failure_code = FailureCode.NONE
            diag_reason = "Skill succeeded."
        else:
            runtime_state["first_failure_seen"] = True
            failure_code, diag_reason = diagnose_failure_from_signals(
                skill_name=skill_name,
                progress_trace=progress_trace,
                diagnostics=diagnostics,
                verifier_code=last_assessment_dict.get("failure_code"),
            )
            runtime_state["failure_codes_seen"].append(failure_code.value)

        final_p_now = progress_trace[-1] if progress_trace else (1.0 if success else 0.0)
        prog_gain = (max(progress_trace) - progress_trace[0]) if len(progress_trace) >= 2 else 0.0
        # For multi-subgoal `pi0_doubled` (check_pick_criteria=False), `success` is only True if
        # the entire episode terminates; an intermediate subgoal making clear Robometer progress
        # (not early-stopped and gain >= 0.12 or final_p >= 0.55) must NOT count as a stall strike!
        made_subgoal_progress = (
            success
            or (
                not check_pick_criteria
                and not early_stopped
                and (prog_gain >= 0.12 or final_p_now >= 0.55)
            )
        )
        ep_strikes = int(os.environ.get("RPENT_EPISODE_ESCALATE_STRIKES", "3"))
        ep_max_p_cap = float(os.environ.get("RPENT_EPISODE_ESCALATE_MAX_PROG", "0.55"))
        ep_esc = False
        ep_t0_now = getattr(self, "_pv_ep_t0", runtime_state["ep_t0"])
        ep_el_now = time.perf_counter() - float(ep_t0_now)
        if success and check_pick_criteria:
            runtime_state["any_pick_succeeded"] = True
            runtime_state["last_pick_elapsed_s"] = round(ep_el_now, 2)
        if early_stopped:
            runtime_state["events"].append({
                "elapsed_s": round(ep_el_now, 2),
                "kind": "tier1_skill_early_stop",
                "skill": skill_name,
                "failure_code": failure_code.value,
                "progress": round(final_p_now, 4),
                "reason": diag_reason[:160],
            })
        if made_subgoal_progress:
            self._ep_consecutive_vla_fails = 0
            self._ep_failed_skill_progs = []
            escalate = self._pv_gate.record_skill_outcome(f"{skill_name}:{prompt[:40]}", True)
        else:
            self._ep_consecutive_vla_fails += 1
            self._ep_failed_skill_progs.append(final_p_now)
            skill_esc = self._pv_gate.record_skill_outcome(f"{skill_name}:{prompt[:40]}", False)
            # Episode-level progress-gated human-takeover escalation:
            # Fires after `ep_strikes` consecutive stalled/failed VLA calls whose progress
            # stayed low (`max(failed_progs) < ep_max_p_cap`) and flat (`delta < 0.08`),
            # protecting active carries within carry_grace_s after the last successful pick.
            flat_gain = (
                len(self._ep_failed_skill_progs) >= 2
                and (self._ep_failed_skill_progs[-1] - self._ep_failed_skill_progs[-2]) < 0.08
            )
            recent_low = max(self._ep_failed_skill_progs[-ep_strikes:]) < ep_max_p_cap
            carry_grace_s = float(os.environ.get("RPENT_EP_CARRY_GRACE_S", "120.0"))
            last_pick_t = runtime_state.get("last_pick_elapsed_s")
            carrying_protected = (
                runtime_state.get("any_pick_succeeded", False)
                and last_pick_t is not None
                and (ep_el_now - float(last_pick_t)) < carry_grace_s
            )
            ep_esc = (
                early_stop
                and not carrying_protected
                and ep_el_now >= 150.0
                and self._ep_consecutive_vla_fails >= ep_strikes
                and recent_low
                and flat_gain
            )
            escalate = bool(skill_esc or ep_esc)
            if ep_esc:
                runtime_state["escalated_human"] = True
                runtime_state["events"].append({
                    "elapsed_s": round(ep_el_now, 2),
                    "kind": "tier1_vla_escalation",
                    "skill": skill_name,
                    "failure_code": failure_code.value,
                    "progress": round(final_p_now, 4),
                    "reason": diag_reason[:160],
                })
        if escalate:
            runtime_state["escalated_human"] = True

        receipt = SkillReceipt(
            skill_name=skill_name,
            policy_backend=self._skill_router.active_name,
            instruction=prompt,
            success=success,
            terminated=bool(self.env.terminated),
            truncated=bool(self.env.truncated),
            early_stopped=early_stopped,
            escalated_human=escalate,
            chunks_used=chunks_used,
            max_chunks=max_chunks,
            elapsed_s=elapsed_s,
            failure_code=failure_code,
            progress_trace=progress_trace,
            final_progress=progress_trace[-1] if progress_trace else (1.0 if success else 0.0),
            diagnostics=diagnostics,
            verifier_summary=last_assessment_dict,
        )
        runtime_state["receipts"].append(receipt.to_dict())

        # Return RPent-compatible dict enriched with structured failure diagnosis & recovery hints
        out = {
            "name": "pick" if check_pick_criteria else "pi0_doubled",
            "instruction": prompt,
            "success": success,
            "task_success": bool(self.env.terminated),
            "contact_skill_executed": chunks_used > 0,
            "chunks_used": chunks_used,
            "max_chunks": max_chunks,
            "peak_lift_m": post_min_peak_z - min_z,
            "min_gripper_opening": min_grip,
            "final_gripper_opening": last_grip,
            "terminated": bool(self.env.terminated),
            "truncated": bool(self.env.truncated),
            "diagnostics": diagnostics,
            # Enriched Process-Verified fields consumed by Planner & PV Adapter
            "pv_receipt": {
                "policy_backend": receipt.policy_backend,
                "early_stopped": early_stopped,
                "escalated_human": escalate,
                "failure_code": failure_code.value,
                "final_progress": round(receipt.final_progress, 4),
                "diagnosis": diag_reason,
                "recommended_action": (
                    "Escalate to human takeover: repeated stalled attempts with flat progress."
                    if escalate
                    else ("Proceed to next subgoal." if success else diag_reason)
                ),
            },
        }
        # Cleanly end episode via `_ApiRunObserver` finish hook on Tier-1 VLA escalation
        if ep_esc and not self.env.terminated:
            runtime_state["episode_early_stopped"] = True
            runtime_state["escalated_human"] = True
            runtime_state["escalated_human_terminate"] = True
            runtime_state["escalation_summary"] = (
                f"Process-Verified Safety Escalation after {self._ep_consecutive_vla_fails} consecutive "
                f"stalled VLA attempts (recent_max_progress={max(self._ep_failed_skill_progs[-ep_strikes:]):.2f}): {diag_reason}"
            )
            out["interrupted"] = True
            out["_finish"] = {
                "status": "escalated_human",
                "summary": runtime_state["escalation_summary"],
            }
        return out

    def patched_pi0_pick(self, prompt: str, *, max_chunks: int = 24, lift_thresh: float = 0.05, gripper_closed_thresh: float = 0.06):
        return _run_verified_skill(
            self,
            skill_name="pi0_pick",
            prompt=prompt,
            max_chunks=max_chunks,
            lift_thresh=lift_thresh,
            gripper_closed_thresh=gripper_closed_thresh,
            check_pick_criteria=True,
        )

    def patched_pi0_doubled(self, prompt: str, *, max_chunks: int = 20):
        return _run_verified_skill(
            self,
            skill_name="pi0_doubled",
            prompt=prompt,
            max_chunks=max_chunks,
            check_pick_criteria=False,
        )

    libero_tools.LiberoPrimitives.__init__ = patched_init
    libero_tools.LiberoPrimitives.pi0_pick = patched_pi0_pick
    libero_tools.LiberoPrimitives.pi0_doubled = patched_pi0_doubled
    if orig_segment is not None and patched_segment is not None:
        libero_tools.LiberoPrimitives.segment = patched_segment

    # Tier-2 Episode-Level Robometer-4B Monitor (V3 EMA + Sliding-Window Plateau + Carry-Grace)
    # Covers ALL motion primitives (`move_to`, `move_pose`, `release`, `set_gripper`, `pi0_*`).
    # Unlike V2's brittle lifetime `max_episode_progress` lock (disabled forever by 1 noisy frame),
    # V3 tracks an EMA-smoothed progress curve + sliding-window span + post-pick carry grace window
    # + suite-aware horizon offset (`libero_10_*` gets +ep_long_bonus_s).
    try:
        import robots.libero.toolkit as libero_tk
        orig_get_env_state = getattr(libero_tk.LiberoToolkit, "get_env_state", None)
        if orig_get_env_state is not None and not getattr(orig_get_env_state, "_pv_patched", False):
            ep_verify_every = int(os.environ.get("RPENT_EP_VERIFY_EVERY", "2"))
            ep_min_elapsed_s = float(os.environ.get("RPENT_EP_MIN_ELAPSED_S", "240.0"))
            ep_long_bonus_s = float(os.environ.get("RPENT_EP_LONG_BONUS_S", "90.0"))
            ep_tau_delta = float(os.environ.get("RPENT_EP_TAU_DELTA", "0.025"))
            ep_stall_patience = int(os.environ.get("RPENT_EP_STALL_PATIENCE", "3"))
            ep_max_prog = float(os.environ.get("RPENT_EP_MAX_PROG", "0.58"))
            ep_ema_alpha = float(os.environ.get("RPENT_EP_EMA_ALPHA", "0.55"))
            ep_carry_grace_s = float(os.environ.get("RPENT_EP_CARRY_GRACE_S", "120.0"))
            ep_post_pick_max_prog = float(os.environ.get("RPENT_EP_POST_PICK_MAX_PROG", "0.72"))
            cur_suite = os.environ.get("RPENT_CURRENT_SUITE", "")
            effective_min_elapsed_s = ep_min_elapsed_s + (ep_long_bonus_s if "libero_10" in cur_suite else 0.0)

            def patched_get_env_state(self, *, command, result, elapsed_s):
                out = orig_get_env_state(self, command=command, result=result, elapsed_s=elapsed_s)
                if not verifier.enabled:
                    return out
                motion_idx = int(getattr(self, "_pv_motion_steps", 0)) + 1
                self._pv_motion_steps = motion_idx
                runtime_state["consecutive_non_motion_turns"] = 0
                runtime_state["last_motion_t"] = time.perf_counter()
                act_name = str((command or {}).get("action", ""))
                already_solved = bool(getattr(self, "_solved", False))
                if already_solved:
                    return out

                should_score = (motion_idx % max(1, ep_verify_every) == 0) or act_name.startswith("pi0_")
                if should_score and hasattr(self, "_primitives") and self._primitives is not None:
                    prims = self._primitives
                    clip = prims.frame_slice(0)
                    last_obs = getattr(prims, "_last_obs", None) or {}
                    task_desc = last_obs.get("task_descriptions") or ""
                    if isinstance(task_desc, (list, tuple)):
                        task_desc = str(task_desc[0]) if task_desc else ""
                    else:
                        task_desc = str(task_desc)
                    if not task_desc:
                        task_desc = str(getattr(self, "_task_description", "") or "complete the manipulation task")
                    if clip:
                        v_out = verifier.score_frames(task_desc, clip, max_frames=8)
                        if v_out.get("error"):
                            return out
                        ep_t0 = getattr(prims, "_pv_ep_t0", runtime_state["ep_t0"])
                        ep_elapsed_s = (time.perf_counter() - float(ep_t0)) if ep_t0 is not None else float(elapsed_s)
                        prog = float(v_out.get("progress", 0.0))
                        sp = float(v_out.get("success_prob", 0.0))
                        trace = runtime_state["episode_progress_trace"]
                        prev_p = float(trace[-1]["progress"]) if trace else 0.0
                        prev_ema = float(trace[-1].get("ema_progress", prev_p)) if trace else prog
                        ema_p = prog if not trace else (ep_ema_alpha * prog + (1.0 - ep_ema_alpha) * prev_ema)
                        delta_p = prog - prev_p
                        delta_ema = ema_p - prev_ema
                        runtime_state["max_episode_progress"] = max(runtime_state["max_episode_progress"], prog)
                        runtime_state["max_progress"] = max(runtime_state["max_progress"], prog)
                        runtime_state["ema_episode_progress"] = round(ema_p, 4)

                        any_pick = bool(runtime_state.get("any_pick_succeeded", False))
                        active_max_p = ep_post_pick_max_prog if any_pick else ep_max_prog

                        stalls = int(getattr(self, "_pv_ep_stalls", 0))
                        if len(trace) >= 1 and delta_ema < ep_tau_delta and ema_p < active_max_p:
                            stalls += 1
                        else:
                            stalls = 0
                        self._pv_ep_stalls = stalls

                        # Sliding-window plateau span across last 3 checks (immune to 1-frame spikes)
                        recent_emas = [float(pt.get("ema_progress", pt.get("progress", 0.0))) for pt in trace[-2:]] + [ema_p]
                        window_span = (max(recent_emas) - min(recent_emas)) if len(recent_emas) >= 3 else 1.0
                        recent_max = max(recent_emas)

                        trace.append({
                            "motion_step": motion_idx,
                            "elapsed_s": round(float(ep_elapsed_s), 2),
                            "action_elapsed_s": round(float(elapsed_s), 2),
                            "action": act_name,
                            "progress": round(prog, 4),
                            "ema_progress": round(ema_p, 4),
                            "delta": round(delta_p, 4),
                            "delta_ema": round(delta_ema, 4),
                            "window_span": round(window_span, 4),
                            "success_prob": round(sp, 4),
                            "stalls": stalls,
                            "any_pick": any_pick,
                        })

                        if early_stop:
                            out["pv_episode_monitor"] = {
                                "episode_progress": round(prog, 4),
                                "ema_progress": round(ema_p, 4),
                                "delta_ema": round(delta_ema, 4),
                                "peak_progress": round(runtime_state["max_episode_progress"], 4),
                                "episode_elapsed_s": round(float(ep_elapsed_s), 1),
                                "consecutive_stalls": stalls,
                                "status": "stalling" if stalls >= 2 else "progressing",
                            }
                            last_pick_t = runtime_state.get("last_pick_elapsed_s")
                            carrying_ok = (
                                (not any_pick)
                                or (last_pick_t is not None and (float(ep_elapsed_s) - float(last_pick_t)) >= ep_carry_grace_s)
                                or (float(ep_elapsed_s) >= effective_min_elapsed_s + ep_carry_grace_s)
                            )
                            plateau_confirmed = (stalls >= ep_stall_patience) or (
                                len(trace) >= ep_stall_patience + 1
                                and stalls >= max(2, ep_stall_patience - 1)
                                and window_span < (1.5 * ep_tau_delta)
                            )
                            if (
                                float(ep_elapsed_s) >= effective_min_elapsed_s
                                and carrying_ok
                                and plateau_confirmed
                                and ema_p < active_max_p
                                and recent_max < (active_max_p + 0.08)
                            ):
                                runtime_state["early_stop_count"] += 1
                                runtime_state["episode_early_stopped"] = True
                                runtime_state["escalated_human"] = True
                                runtime_state["escalated_human_terminate"] = True
                                runtime_state["first_failure_seen"] = True
                                runtime_state["failure_codes_seen"].append(FailureCode.PROGRESS_STALL.value)
                                runtime_state["escalation_summary"] = (
                                    f"Episode-level Robometer V3 EMA early-stop at t={float(ep_elapsed_s):.1f}s "
                                    f"(motion_step={motion_idx}, ema_p={ema_p:.2f}, raw_p={prog:.2f}, "
                                    f"span={window_span:.3f}, stalls={stalls}): stalled without visual task progress."
                                )
                                runtime_state["events"].append({
                                    "elapsed_s": round(float(ep_elapsed_s), 2),
                                    "kind": "tier2_ema_early_stop",
                                    "action": act_name,
                                    "failure_code": FailureCode.PROGRESS_STALL.value,
                                    "progress": round(ema_p, 4),
                                    "reason": runtime_state["escalation_summary"][:160],
                                })
                                out["interrupted"] = True
                                out["_finish"] = {
                                    "status": "escalated_human",
                                    "summary": runtime_state["escalation_summary"],
                                }
                return out

            patched_get_env_state._pv_patched = True  # type: ignore[attr-defined]
            libero_tk.LiberoToolkit.get_env_state = patched_get_env_state
    except Exception:
        pass

    # Hook `_ApiRunObserver.observe_tool`:
    #   (1) Cleanly halts `api_loop` when Tier-1/Tier-2 sets `escalated_human_terminate`
    #   (2) V3 Non-Motion Perception Spin-Loop Guard: catches episodes stuck spinning in
    #       `segment`/`back_project`/`view_env_state` loops without ever moving the robot.
    try:
        import rpent.planner.api_loop as api_loop_mod
        obs_cls = getattr(api_loop_mod, "_ApiRunObserver", None)
        if obs_cls is not None and not getattr(obs_cls.observe_tool, "_pv_patched", False):
            orig_observe_tool = obs_cls.observe_tool
            ep_spin_limit = int(os.environ.get("RPENT_EP_SPIN_LIMIT", "18"))
            ep_spin_timeout_s = float(os.environ.get("RPENT_EP_SPIN_TIMEOUT_S", "320.0"))
            _MOTION_TOOLS = {"move_to", "move_pose", "pi0_pick", "pi0_doubled", "release", "set_gripper"}
            _PERCEP_TOOLS = {"segment", "back_project", "view_env_state", "read_image", "view_camera_meta"}

            def patched_observe_tool(self, event, usage):
                completed = orig_observe_tool(self, event, usage)
                tname = str(
                    getattr(event, "tool_name", None)
                    or getattr(event, "name", None)
                    or (event.get("name") if isinstance(event, dict) else "")
                    or ""
                )
                now = time.perf_counter()
                if tname in _MOTION_TOOLS:
                    runtime_state["consecutive_non_motion_turns"] = 0
                    runtime_state["last_motion_t"] = now
                elif tname in _PERCEP_TOOLS:
                    runtime_state["consecutive_non_motion_turns"] = int(
                        runtime_state.get("consecutive_non_motion_turns", 0)
                    ) + 1
                    no_motion_s = now - float(runtime_state.get("last_motion_t", now))
                    ep_el = now - float(runtime_state.get("ep_t0", now))
                    if (
                        early_stop
                        and self.finish_result is None
                        and not runtime_state.get("escalated_human_terminate")
                        and runtime_state["consecutive_non_motion_turns"] >= ep_spin_limit
                        and no_motion_s >= ep_spin_timeout_s
                    ):
                        runtime_state["early_stop_count"] += 1
                        runtime_state["episode_early_stopped"] = True
                        runtime_state["escalated_human"] = True
                        runtime_state["escalated_human_terminate"] = True
                        runtime_state["first_failure_seen"] = True
                        runtime_state["failure_codes_seen"].append(FailureCode.SAM3_GROUNDING_MISS.value)
                        runtime_state["escalation_summary"] = (
                            f"Perception spin-loop early-stop at t={ep_el:.1f}s "
                            f"({runtime_state['consecutive_non_motion_turns']} consecutive perception calls, "
                            f"{no_motion_s:.0f}s since last motion)."
                        )
                        runtime_state["events"].append({
                            "elapsed_s": round(ep_el, 2),
                            "kind": "tier2_spin_loop_stop",
                            "action": tname,
                            "failure_code": FailureCode.SAM3_GROUNDING_MISS.value,
                            "progress": round(float(runtime_state.get("ema_episode_progress", 0.0)), 4),
                            "reason": runtime_state["escalation_summary"][:160],
                        })

                if runtime_state.get("escalated_human_terminate") and self.finish_result is None:
                    self.finish_result = {
                        "_finish": True,
                        "status": "escalated_human",
                        "summary": runtime_state.get("escalation_summary", "Process-Verified Early-Stop Escalation"),
                    }
                return completed

            patched_observe_tool._pv_patched = True  # type: ignore[attr-defined]
            obs_cls.observe_tool = patched_observe_tool
    except Exception:
        pass

    # Patch RPent's `robots.libero.prompt_bundle.system_prompt` to inject PV protocol & optional compact TSM/GM memory
    try:
        import robots.libero.prompt_bundle as pb
        orig_sys_prompt = getattr(pb, "system_prompt", None)
        if orig_sys_prompt is not None and not getattr(orig_sys_prompt, "_pv_patched", False):
            def patched_system_prompt(variables=None):
                tree = orig_sys_prompt(variables)
                if isinstance(tree, dict):
                    tree = dict(tree)
                    if verifier.enabled:
                        tree["PROCESS VERIFIER & 3-RULE RECOVERY PROTOCOL"] = (
                            "Each `pi0_pick` and `pi0_doubled` call returns a `pv_receipt` monitored by "
                            "Robometer-4B (`final_progress` in [0,1], `early_stopped`) plus 3-rule failure diagnosis "
                            "(`failure_code` in {NONE, PROGRESS_STALL, GRIPPER_SLIP_OR_NO_LIFT, SAM3_GROUNDING_MISS}). "
                            "When `early_stopped=True` or `success=False`, DO NOT blindly repeat the same prompt: "
                            "read `failure_code` and `diagnosis`, re-observe (`view_env_state`/`segment`), fix the "
                            "grounding/staging offset or subgoal decomposition, and retry."
                        )
                    if memory_mode == "compact" and memory_root:
                        suite = os.environ.get("RPENT_CURRENT_SUITE", "")
                        task_id = int(os.environ.get("RPENT_CURRENT_TASK", "0") or 0)
                        mem = _read_memory_summary(memory_root, suite, task_id)
                        if mem:
                            tree["COMPACT EXPERIENCE MEMORY (TSM/GM)"] = mem
                return tree
            patched_system_prompt._pv_patched = True  # type: ignore[attr-defined]
            pb.system_prompt = patched_system_prompt
    except Exception:
        pass

    return runtime_state


def write_pv_episode_summary(output_dir: Path, runtime_state: dict[str, Any], solved: bool) -> Path:
    """Persist structured runtime telemetry (`pv_summary.json`) alongside RPent's transcript."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "solved": bool(solved),
        "recovered_after_failure": bool(solved and runtime_state.get("first_failure_seen")),
        "max_progress": round(float(runtime_state.get("max_progress", 0.0)), 4),
        "max_episode_progress": round(float(runtime_state.get("max_episode_progress", 0.0)), 4),
        "ema_episode_progress": round(float(runtime_state.get("ema_episode_progress", 0.0)), 4),
        "early_stop_count": int(runtime_state.get("early_stop_count", 0)),
        "episode_early_stopped": bool(runtime_state.get("episode_early_stopped", False)),
        "escalated_human": bool(runtime_state.get("escalated_human", False)),
        "escalation_summary": str(runtime_state.get("escalation_summary", "")),
        "failure_codes_seen": runtime_state.get("failure_codes_seen", []),
        "n_skill_calls": len(runtime_state.get("receipts", [])),
        "skill_policy": runtime_state.get("skill_policy", "pi05"),
        "memory_mode": runtime_state.get("memory_mode", "none"),
        "early_stop_enabled": runtime_state.get("early_stop", False),
        "disable_replan": runtime_state.get("disable_replan", False),
        "episode_progress_trace": runtime_state.get("episode_progress_trace", []),
        "events": runtime_state.get("events", []),
        "receipts": runtime_state.get("receipts", []),
    }
    p = output_dir / "pv_summary.json"
    p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return p
