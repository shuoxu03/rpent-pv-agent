"""Comprehensive CPU-only unit & integration tests for `rpent-pv-agent`.

Verifies all custom modules without a GPU:
  1. Manifest 200 generation & disjointness of train/val/eval init seeds
  2. Mock Process Verifier FastAPI service (/health, /verify) + client
  3. Dual-Frame Hysteresis Early-Stop Gate & 4-class Failure Diagnosis + Human-Takeover Escalation
  4. Unified SkillPolicyRouter latency tracking & multi-policy switching
  5. Process-Verified Adapter (`rpent_libero_pv`) shaped reward bounds (anti-reward-hacking)
  6. Memory-Conditioned Dropout Recovery RFT dataset builder
  7. Verifier threshold calibration (bounding false-positive early-stop rate <= 5%)
  8. Runtime/Replay Teaching Episode exporter + Markdown Report + Side-by-Side Demo MP4 generator
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.build_manifest_200 import generate as generate_manifest  # noqa: E402
from configs.build_manifest_hard4 import build_hard4_manifest  # noqa: E402
from eval_suite.make_report_and_video import build_side_by_side_demo, render_markdown_report  # noqa: E402
from eval_suite.runtime_replay import parse_run_directory  # noqa: E402
from rl_pv.adapter_pv import compute_shaped_reward  # noqa: E402
from rl_pv.train_rft_dpo_lora import build_rft_dataset  # noqa: E402
from skill_api.policy_router import SkillPolicyRouter  # noqa: E402
from skill_api.protocol import FailureCode, SafetyBudget  # noqa: E402
from verifier.client import EarlyStopAndEscalationGate, ProcessVerifierClient, diagnose_failure_from_signals  # noqa: E402
from verifier.robometer_service import MockVerifierEngine, build_app  # noqa: E402
from verifier.train_verifier_lora import calibrate_threshold  # noqa: E402


def test_manifest_200_balanced_and_disjoint(tmp_path: Path):
    generate_manifest(tmp_path)
    manifest = json.loads((tmp_path / "eval_manifest_200.json").read_text())
    assert manifest["total_episodes"] == 200
    assert len(manifest["suites"]) == 8
    tasks = [json.loads(l) for l in (tmp_path / "eval_tasks_200.jsonl").read_text().splitlines()]
    assert len(tasks) == 40
    for row in tasks:
        assert set(row["init_ids"]).isdisjoint(row["eval_init_ids"])
        assert set(row["init_ids"]).isdisjoint(row["val_init_ids"])
        assert set(row["eval_init_ids"]).isdisjoint(row["val_init_ids"])

    # Also verify V2 Hard-4 manifest (goal_task, goal_swap, 10_task, 10_swap)
    j4, m4 = build_hard4_manifest(tmp_path / "h4", eval_seeds=3, val_seeds=2, tasks_per_suite=5)
    h4 = json.loads(m4.read_text())
    assert h4["total_tasks"] == 20 and h4["total_eval_episodes"] == 60 and h4["total_val_episodes"] == 40
    assert set(h4["eval_seeds"]).isdisjoint(h4["val_seeds"])
    assert len(j4.read_text().splitlines()) == 20


def test_3rule_sam3_diagnosis():
    code, msg = diagnose_failure_from_signals(
        skill_name="pi0_pick",
        progress_trace=[0.1, 0.12],
        diagnostics={"descent_done": False, "last_sam3_found": False},
    )
    assert code == FailureCode.SAM3_GROUNDING_MISS and "SAM3" in msg


def test_early_stop_gate_and_human_escalation():
    gate = EarlyStopAndEscalationGate(SafetyBudget(stall_delta=0.02, stall_patience=2, max_retries_before_escalate=2))
    # Progressing chunks should not trigger early stop
    a1 = gate.update_chunk(chunk_idx=2, elapsed_s=1.0, progress=0.20, success_prob=0.1)
    assert not a1.should_early_stop
    a2 = gate.update_chunk(chunk_idx=4, elapsed_s=2.0, progress=0.35, success_prob=0.2)
    assert not a2.should_early_stop
    # Two stalled chunks after warmup -> early stop!
    a3 = gate.update_chunk(chunk_idx=6, elapsed_s=3.0, progress=0.355, success_prob=0.2)
    assert not a3.should_early_stop
    a4 = gate.update_chunk(
        chunk_idx=8, elapsed_s=4.0, progress=0.36, success_prob=0.2,
        skill_name="pick", diagnostics={"descent_done": True, "min_gripper_opening": 0.03, "post_min_ascent_m": 0.01, "final_gripper_opening": 0.07},
    )
    assert a4.should_early_stop
    assert a4.failure_code == FailureCode.GRASP_SLIP
    # Repeated failure triggers human escalation on 2nd failure
    assert gate.record_skill_outcome("pick:mug", success=False) is False
    assert gate.record_skill_outcome("pick:mug", success=False) is True
    assert gate.record_skill_outcome("pick:mug", success=True) is False


def test_shaped_reward_anti_hacking_bounds():
    # Even a failing episode with max_progress=1.0 MUST score strictly below a solved episode with 0 progress
    r_fail_max = compute_shaped_reward(solved=False, max_progress=1.0, recovered_after_failure=True, turns_used=5)
    r_solved_min = compute_shaped_reward(solved=True, max_progress=0.0, recovered_after_failure=False, turns_used=40)
    assert r_fail_max <= 0.35
    assert r_solved_min >= 0.85
    assert r_solved_min > r_fail_max
    # Recovery after failure gets bonus over plain solve with same turns
    r_plain = compute_shaped_reward(solved=True, max_progress=0.9, recovered_after_failure=False, turns_used=12)
    r_recov = compute_shaped_reward(solved=True, max_progress=0.9, recovered_after_failure=True, turns_used=12)
    assert r_recov > r_plain


def test_skill_policy_router_multi_backend():
    class DummyPolicy:
        def __init__(self, val):
            self.val = val
        def predict_action_batch(self, obs, mode="eval"):
            return np.full((1, 5, 7), self.val, dtype=np.float32), {"ok": True}

    router = SkillPolicyRouter(DummyPolicy(1.0), primary_name="pi05")
    router.register("dp_act", DummyPolicy(2.0))
    act1, meta1 = router.predict_action_batch({"states": np.zeros(8)})
    assert float(act1[0, 0, 0]) == 1.0 and meta1["skill_policy"] == "pi05"
    router.select("dp_act")
    act2, meta2 = router.predict_action_batch({"states": np.zeros(8)})
    assert float(act2[0, 0, 0]) == 2.0 and meta2["skill_policy"] == "dp_act"
    summary = router.summary()
    assert summary["pi05"]["calls"] == 1 and summary["dp_act"]["calls"] == 1


def test_mock_verifier_http_server_roundtrip():
    app = build_app(MockVerifierEngine())
    config = uvicorn.Config(app, host="127.0.0.1", port=18991, log_level="error")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    client = ProcessVerifierClient("http://127.0.0.1:18991")
    for _ in range(30):
        if client.health():
            break
        time.sleep(0.1)
    assert client.health()
    frames = [np.full((64, 64, 3), i * 30, dtype=np.uint8) for i in range(4)]
    res = client.score_frames("pick up the red mug", frames, diagnostics={"skill_name": "pick"})
    assert 0.0 <= res["progress"] <= 1.0
    assert res["backend"] == "mock"
    server.should_exit = True
    th.join(timeout=3)


def test_runtime_replay_calibration_rft_and_video(tmp_path: Path):
    # Create synthetic RPent episode directories (1 failed baseline, 1 recovered ours)
    ep_base = tmp_path / "base" / "libero_goal_swap" / "task_00" / "seed_001" / "attempt_00"
    ep_ours = tmp_path / "ours" / "libero_goal_swap" / "task_00" / "seed_001" / "attempt_00"
    ep_base.mkdir(parents=True)
    ep_ours.mkdir(parents=True)

    dummy_vid = [np.full((64, 64, 3), (i * 20) % 255, dtype=np.uint8) for i in range(10)]
    imageio.mimsave(str(ep_base / "episode.mp4"), dummy_vid, fps=10)
    imageio.mimsave(str(ep_ours / "episode.mp4"), dummy_vid, fps=10)

    (ep_base / "transcript_001.json").write_text(json.dumps({
        "solved": False, "elapsed_s": 52.0,
        "stats": {"turns_used": 18, "tool_calls": 14, "total_input_tokens": 12000, "total_output_tokens": 1400},
        "messages": [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "fail"}],
    }))
    (ep_ours / "transcript_001.json").write_text(json.dumps({
        "solved": True, "elapsed_s": 31.0,
        "stats": {"turns_used": 9, "tool_calls": 7, "total_input_tokens": 6800, "total_output_tokens": 750},
        "messages": [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "recover"}],
    }))
    (ep_ours / "pv_summary.json").write_text(json.dumps({
        "solved": True, "recovered_after_failure": True, "max_progress": 0.96,
        "early_stop_count": 1, "escalated_human": False,
        "failure_codes_seen": ["grasp_slip"], "n_skill_calls": 2, "skill_policy": "pi05",
        "receipts": [{"progress_trace": [0.1, 0.25, 0.26, 0.26, 0.96]}],
    }))

    _, s_base = parse_run_directory(tmp_path / "base", "baseline_rlv006")
    _, s_ours = parse_run_directory(tmp_path / "ours", "pv_early_stop_rft")
    assert s_base["success_rate"] == 0.0 and s_ours["success_rate"] == 1.0
    assert s_base["failed_mean_elapsed_s"] == 52.0 and s_ours["solved_mean_elapsed_s"] == 31.0
    assert s_ours["time_per_success_s"] == 31.0
    assert s_ours["recovery_sr"] == 1.0 and s_ours["early_stop_total"] == 1

    m1, m2 = tmp_path / "m1.json", tmp_path / "m2.json"
    m1.write_text(json.dumps(s_base))
    m2.write_text(json.dumps(s_ours))
    md = render_markdown_report([m1, m2], tmp_path / "REPORT.md")
    assert "pv_early_stop_rft" in md and "libero_goal_swap" in md and "Time / Success" in md

    # Test Multimodal Proxy RFT dataset builder (reads rl_turns/turn_*.json.gz)
    import gzip
    turns_dir = ep_ours / "rl_turns"
    turns_dir.mkdir(parents=True)
    (turns_dir / "turn_0001.json.gz").write_bytes(
        gzip.compress(json.dumps({
            "messages": [{"role": "user", "content": "pick"}],
            "request": {"tools": []},
            "prompt_token_ids": [1, 2, 3],
            "output_token_ids": [4, 5],
        }).encode("utf-8"))
    )
    rft_stats = build_rft_dataset([tmp_path / "ours"], tmp_path / "rft.jsonl")
    assert rft_stats["episodes_solved"] == 1 and rft_stats["episodes_recovered"] == 1 and rft_stats["total_turn_samples"] == 1

    # Test Verifier threshold calibration
    scores_file = tmp_path / "scores.jsonl"
    scores_file.write_text(
        json.dumps({"solved": False, "progress_trace": [0.1, 0.11, 0.11, 0.12]}) + "\n"
        + json.dumps({"solved": True, "progress_trace": [0.1, 0.35, 0.65, 0.95]}) + "\n"
    )
    cal = calibrate_threshold(scores_file, tmp_path / "tau.json", max_fp_rate=0.05)
    assert cal["fp_rate"] <= 0.05 and cal["f1"] == 1.0

    # Test Side-by-Side Demo MP4 generation
    out_mp4 = build_side_by_side_demo(ep_base / "episode.mp4", ep_ours / "episode.mp4", tmp_path / "demo.mp4", ours_pv_summary=ep_ours / "pv_summary.json")
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000


def test_v3_kl_ppo_loss_paired_stats_and_ema_calibration(tmp_path: Path):
    import torch
    from eval_suite.runtime_replay import compute_paired_statistics
    from rl_pv.train_rft_dpo_lora import compute_policy_loss
    from verifier.train_verifier_lora import calibrate_episode_gate

    # 1. Zero-VRAM Schulman k3 KL is 0 when lp == ref_lp and strictly > 0 when shifted
    ref_lp = torch.tensor([-0.5, -1.2, -0.1], dtype=torch.float32)
    lp_same = ref_lp.clone().requires_grad_(True)
    loss0, nll0, kl0, _ = compute_policy_loss(lp_same, ref_lp, mode="kl_rft", advantage=1.0, kl_beta=0.1)
    assert abs(float(kl0.item())) < 1e-6
    loss0.backward()
    assert lp_same.grad is not None

    lp_shift = (ref_lp - 0.3).clone().detach().requires_grad_(True)
    loss_ppo, _, kl1, cfrac = compute_policy_loss(lp_shift, ref_lp, mode="offline_ppo", advantage=-0.8, kl_beta=0.05)
    assert float(kl1.item()) > 0.0 and 0.0 <= cfrac <= 1.0
    loss_ppo.backward()
    assert lp_shift.grad is not None

    # 2. Paired statistics (bootstrap 95% CI + exact McNemar + paired permutation)
    recs_a = [
        {"suite": "libero_goal_task", "task_id": i, "seed": 1, "solved": (i < 2), "total_elapsed_s": 500.0 if i >= 2 else 250.0, "harness_variant": "A"}
        for i in range(10)
    ]
    recs_b = [
        {"suite": "libero_goal_task", "task_id": i, "seed": 1, "solved": (i < 5), "total_elapsed_s": 240.0, "harness_variant": "B"}
        for i in range(10)
    ]
    st = compute_paired_statistics(recs_a, recs_b, "A", "B", n_boot=500)
    assert st["n_paired"] == 10 and st["delta_sr_pp"] == 30.0
    assert st["delta_time_s"] < -150.0 and st["time_paired_perm_p"] < 0.05

    # 3. V3 EMA episode calibration + ROC-AUC + Pareto export
    traces = tmp_path / "ep_traces.jsonl"
    traces.write_text(
        json.dumps({"suite": "libero_goal_task", "solved": True, "elapsed_s": 240.0,
                    "episode_progress_trace": [{"elapsed_s": 60, "progress": 0.2}, {"elapsed_s": 120, "progress": 0.55}, {"elapsed_s": 200, "progress": 0.92}]}) + "\n"
        + json.dumps({"suite": "libero_goal_task", "solved": False, "elapsed_s": 880.0,
                      "episode_progress_trace": [{"elapsed_s": 60, "progress": 0.15}, {"elapsed_s": 120, "progress": 0.16},
                                                 {"elapsed_s": 180, "progress": 0.16}, {"elapsed_s": 240, "progress": 0.17},
                                                 {"elapsed_s": 300, "progress": 0.17}]}) + "\n"
    )
    gate = calibrate_episode_gate(traces, tmp_path / "gate.json", max_fp_rate=0.05)
    assert gate["fp_rate"] <= 0.05 and gate["mean_failed_s_saved"] > 400.0 and gate["roc_auc_max"] == 1.0
    assert (tmp_path / "pareto_and_roc.json").exists()
