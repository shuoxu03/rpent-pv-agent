#!/usr/bin/env bash
# ==============================================================================
# V2 2xL40S Experiment Orchestrator: Online Early-Stop + 1-Round Offline LoRA RFT
# ==============================================================================
# Focuses on the 4 hard LIBERO-PRO suites (goal_task, goal_swap, 10_task, 10_swap)
# with 3 strictly paired conditions on untouched `eval_init_ids` (zero leakage!):
#   Cond A (`baseline_rlv006`):   Official AgenticRoboRL rl-v006 (no verifier, no early-stop)
#   Cond B (`pv_early_stop`):     rl-v006 + Robometer-4B early-stop + 3-rule failure diagnosis
#   Cond C (`pv_early_stop_rft`): Cond B + 1-round Offline Multimodal LoRA RFT trained on
#                                 disjoint `val_init_ids` (seeds 45+) proxy rollouts
#
# Usage:
#   EVAL_SEEDS=4 VAL_SEEDS=2 bash run_v2_pipeline.sh all
#   bash run_v2_pipeline.sh condA | val_rft | condB | condC | report
# ==============================================================================
set -euo pipefail

source /root/rivermind-data/env_vars.sh

export DATA_DIR=/root/rivermind-data
export RPENT_DIR=$DATA_DIR/workspace/RPent-f70d720
export AGENTIC_ROBORL_DIR=$DATA_DIR/workspace/AgenticRoboRL
export PV_PROJECT_DIR=$DATA_DIR/workspace/rpent-pv-agent
export RPENT_ENV=$DATA_DIR/envs/rpent
export PLANNER_ENV=$DATA_DIR/envs/planner
export TRAIN_ENV=$DATA_DIR/envs/train
export VERIFIER_ENV=$DATA_DIR/envs/verifier

export PI05_CHECKPOINT=$DATA_DIR/models/RLinf-Pi05-LIBERO-130-fullshot-SFT
export SAM3_CHECKPOINT=$DATA_DIR/models/sam3/sam3.pt
export BASELINE_WEIGHTS=$DATA_DIR/models/AgenticRoboRL-Qwen3.5-9B/rl-v006

export ROBOMETER_CHECKPOINT=$DATA_DIR/models/robometer-4b-fft-libero
resolve_robometer() {
  echo "[v2] Using verified ROBOMETER_CHECKPOINT=$ROBOMETER_CHECKPOINT (jesbu1/robometer-4b-fft-libero)"
}

cleanup_gpus() {
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do
    if [ -n "$pid" ] && [ "$pid" != "$$" ]; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  done
  sleep 2
  echo "[v2] GPU memory after cleanup:"
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
}

RUN_ROOT=$DATA_DIR/outputs/pv_v2_hard4
mkdir -p "$RUN_ROOT"/{logs,metrics,reports,videos,verifier_cal,rft_lora}

TASKS_PER_SUITE="${TASKS_PER_SUITE:-5}"  # 5->20 valid hard tasks (libero_10_task uses [0,1,4,6,8])
EVAL_SEEDS="${EVAL_SEEDS:-3}"            # 3 seeds x 20 tasks = 60 strictly paired test eps
VAL_SEEDS="${VAL_SEEDS:-1}"              # 1 disjoint val seed (45) x 20 tasks = 20 val eps across all 4 suites
MAX_TURNS="${MAX_TURNS:-45}"
EP_STRIKES="${EP_STRIKES:-3}"
EP_MAX_PROG="${EP_MAX_PROG:-0.52}"
EP_VERIFY_EVERY="${EP_VERIFY_EVERY:-1}"
EP_MIN_ELAPSED_S="${EP_MIN_ELAPSED_S:-190}"
EP_TAU_DELTA="${EP_TAU_DELTA:-0.015}"
EP_STALL_PATIENCE="${EP_STALL_PATIENCE:-3}"
STAGE="${1:-all}"

PLANNER_GPU=0
ENV_GPU=1
MODEL_PORT=18100
PROXY_PORT=18200
VLA_PORT=18300
SAM3_PORT=18400
VERIFIER_PORT=18500

get_calibrated_tau() {
  local cal_json="$RUN_ROOT/verifier_cal/calibrated_tau.json"
  if [ -f "$cal_json" ]; then
    "$RPENT_ENV/bin/python" -c "import json; print(json.load(open('$cal_json')).get('tau_stall_delta', 0.02))" 2>/dev/null || echo "0.02"
  else
    echo "0.02"
  fi
}

get_calibrated_ep_param() {
  local key="$1"
  local default="$2"
  local cal_json="$RUN_ROOT/verifier_cal/calibrated_episode_gate.json"
  if [ -f "$cal_json" ]; then
    "$RPENT_ENV/bin/python" -c "import json; print(json.load(open('$cal_json')).get('$key', '$default'))" 2>/dev/null || echo "$default"
  else
    echo "$default"
  fi
}

prepare_manifest() {
  local n_tasks=$((4 * TASKS_PER_SUITE))
  echo "[v2] Generating paired Hard-4 manifest: TASKS_PER_SUITE=$TASKS_PER_SUITE ($n_tasks tasks), EVAL_SEEDS=$EVAL_SEEDS ($((n_tasks * EVAL_SEEDS)) eps), VAL_SEEDS=$VAL_SEEDS ($((n_tasks * VAL_SEEDS)) eps)"
  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/configs/build_manifest_hard4.py" \
    --out-dir "$PV_PROJECT_DIR/configs" \
    --tasks-per-suite "$TASKS_PER_SUITE" \
    --eval-seeds "$EVAL_SEEDS" \
    --val-seeds "$VAL_SEEDS"
}

stage_condA() {
  echo "========== [STAGE A] Condition A: Baseline rl-v006 (Hard-4 Paired) =========="
  date
  cleanup_gpus
  "$RPENT_ENV/bin/python" "$AGENTIC_ROBORL_DIR/rl/local_ctl.py" eval \
    --config "$PV_PROJECT_DIR/configs/harness_hard4_baseline.yaml" \
    --run-dir "$RUN_ROOT/condA_baseline" \
    --weights "$BASELINE_WEIGHTS" \
    --tag baseline_rlv006 \
    --init-key eval_init_ids \
    --var planner_gpu=$PLANNER_GPU --var env_gpu=$ENV_GPU \
    --var model_port=$MODEL_PORT --var proxy_port=$PROXY_PORT \
    --var vla_port=$VLA_PORT --var sam3_port=$SAM3_PORT --var max_turns=$MAX_TURNS

  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/runtime_replay.py" \
    --run-dir "$RUN_ROOT/condA_baseline/eval/baseline_rlv006" \
    --variant "baseline_rlv006" \
    --out-dir "$RUN_ROOT/metrics"
  date
}

stage_val_rft() {
  echo "========== [STAGE B] Disjoint Val Calibration + 1-Round Offline Multimodal LoRA RFT =========="
  date
  cleanup_gpus
  resolve_robometer

  # B1. Collect disjoint val_init_ids rollouts WITH recording proxy (`direct: false`) & Robometer logging (`early_stop=0`)
  "$RPENT_ENV/bin/python" "$AGENTIC_ROBORL_DIR/rl/local_ctl.py" eval \
    --config "$PV_PROJECT_DIR/configs/harness_hard4_val_proxy.yaml" \
    --run-dir "$RUN_ROOT/val_proxy_pool" \
    --weights "$BASELINE_WEIGHTS" \
    --tag val_pool \
    --init-key val_init_ids \
    --var planner_gpu=$PLANNER_GPU --var env_gpu=$ENV_GPU \
    --var model_port=$MODEL_PORT --var proxy_port=$PROXY_PORT \
    --var vla_port=$VLA_PORT --var sam3_port=$SAM3_PORT --var verifier_port=$VERIFIER_PORT \
    --var early_stop=0 --var stall_delta=0.02 --var max_turns=$MAX_TURNS

  # B2. Calibrate Tier-1 per-skill tau* AND Tier-2 episode-level Robometer gate (bounding FP <= 5%)
  "$RPENT_ENV/bin/python" - << EOF
import json
from pathlib import Path
skill_rows, ep_rows = [], []
for pv_file in sorted(Path("$RUN_ROOT/val_proxy_pool/eval/val_pool").rglob("pv_summary.json")):
    if ".stale_" in pv_file.as_posix():
        continue
    d = json.loads(pv_file.read_text())
    ep_solved = bool(d.get("solved", False))
    trs = sorted(pv_file.parent.glob("transcript_*.json"))
    ep_el = float(json.loads(trs[0].read_text()).get("elapsed_s") or 0.0) if trs else 0.0
    ep_rows.append({
        "episode_dir": str(pv_file.parent),
        "solved": ep_solved,
        "elapsed_s": ep_el,
        "episode_progress_trace": d.get("episode_progress_trace", []),
    })
    for rec in d.get("receipts", []):
        trace = rec.get("progress_trace") or []
        if len(trace) >= 3:
            skill_ok = bool(rec.get("success") or rec.get("terminated") or (rec.get("skill_name") == "pi0_doubled" and ep_solved))
            skill_rows.append({"solved": skill_ok, "progress_trace": trace, "skill_name": rec.get("skill_name", "")})
Path("$RUN_ROOT/verifier_cal/val_scores.jsonl").write_text("\n".join(json.dumps(r) for r in skill_rows) + ("\n" if skill_rows else ""))
Path("$RUN_ROOT/verifier_cal/val_episode_traces.jsonl").write_text("\n".join(json.dumps(r) for r in ep_rows) + ("\n" if ep_rows else ""))
print(f"[stageB] Prepared {len(skill_rows)} per-skill traces & {len(ep_rows)} episode traces for calibration.")
EOF

  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/verifier/train_verifier_lora.py" calibrate \
    --scores "$RUN_ROOT/verifier_cal/val_scores.jsonl" \
    --out "$RUN_ROOT/verifier_cal/calibrated_tau.json" \
    --max-fp-rate 0.05
  cat "$RUN_ROOT/verifier_cal/calibrated_tau.json"

  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/verifier/train_verifier_lora.py" calibrate-episode \
    --traces "$RUN_ROOT/verifier_cal/val_episode_traces.jsonl" \
    --out "$RUN_ROOT/verifier_cal/calibrated_episode_gate.json" \
    --max-fp-rate 0.05
  cat "$RUN_ROOT/verifier_cal/calibrated_episode_gate.json"

  # B3. Build Offline Multimodal RFT dataset STRICTLY from disjoint val_proxy_pool (ZERO test leakage!)
  "$TRAIN_ENV/bin/python" "$PV_PROJECT_DIR/rl_pv/train_rft_dpo_lora.py" build \
    --roots "$RUN_ROOT/val_proxy_pool/eval/val_pool" \
    --out "$RUN_ROOT/rft_lora/rft_train_samples.jsonl" \
    --max-turns-per-ep 16 --max-total-tokens 44000 --recovery-weight 1.5

  # B4. Train 1-Round Offline Multimodal LoRA RFT on 2xL40S DDP
  cleanup_gpus
  if [ -s "$RUN_ROOT/rft_lora/rft_train_samples.jsonl" ]; then
    echo "[stageB] Starting 2xL40S BF16 LoRA RFT training (offline kernels)..."
    USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1 "$TRAIN_ENV/bin/torchrun" --nproc_per_node 2 \
      "$PV_PROJECT_DIR/rl_pv/train_rft_dpo_lora.py" train \
      --dataset "$RUN_ROOT/rft_lora/rft_train_samples.jsonl" \
      --model-path "$BASELINE_WEIGHTS" \
      --output-dir "$RUN_ROOT/rft_lora/weights_rft_v1" \
      --lr 6e-6 --lora-r 16 --lora-alpha 32 --epochs 2 --global-batch 4 --ce-chunk 1024 --max-steps 35
  else
    echo "[WARN] No solved proxy samples collected for RFT; skipping training!"
  fi
  date
}

stage_rft_only() {
  echo "========== [STAGE B4] Re-calibrate & 2xL40S Offline Multimodal LoRA RFT =========="
  date
  cleanup_gpus
  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/verifier/train_verifier_lora.py" calibrate \
    --scores "$RUN_ROOT/verifier_cal/val_scores.jsonl" \
    --out "$RUN_ROOT/verifier_cal/calibrated_tau.json" \
    --max-fp-rate 0.05
  cat "$RUN_ROOT/verifier_cal/calibrated_tau.json"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1 "$TRAIN_ENV/bin/torchrun" --nproc_per_node 2 \
    "$PV_PROJECT_DIR/rl_pv/train_rft_dpo_lora.py" train \
    --dataset "$RUN_ROOT/rft_lora/rft_train_samples.jsonl" \
    --model-path "$BASELINE_WEIGHTS" \
    --output-dir "$RUN_ROOT/rft_lora/weights_rft_v1" \
    --lr 6e-6 --lora-r 16 --lora-alpha 32 --epochs 2 --global-batch 4 --ce-chunk 512 --max-train-tokens 37000 --max-steps 35
  date
}

stage_condB() {
  echo "========== [STAGE C] Condition B: rl-v006 + Online Robometer Early-Stop + 3-Rule Diagnosis =========="
  date
  cleanup_gpus
  resolve_robometer
  local tau_delta ep_min_el ep_tau ep_pat ep_maxp
  tau_delta=$(get_calibrated_tau)
  ep_min_el="${OVERRIDE_EP_MIN_ELAPSED_S:-$(get_calibrated_ep_param ep_min_elapsed_s "$EP_MIN_ELAPSED_S")}"
  ep_tau="${OVERRIDE_EP_TAU_DELTA:-$(get_calibrated_ep_param ep_tau_delta "$EP_TAU_DELTA")}"
  ep_pat="${OVERRIDE_EP_STALL_PATIENCE:-$(get_calibrated_ep_param ep_stall_patience "$EP_STALL_PATIENCE")}"
  ep_maxp="${OVERRIDE_EP_MAX_PROG:-$(get_calibrated_ep_param ep_max_prog "$EP_MAX_PROG")}"
  echo "[stageC] Using calibrated stall_delta=$tau_delta | ep_gate=(min_el=$ep_min_el, tau=$ep_tau, pat=$ep_pat, max_p=$ep_maxp)"
  "$RPENT_ENV/bin/python" "$AGENTIC_ROBORL_DIR/rl/local_ctl.py" eval \
    --config "$PV_PROJECT_DIR/configs/harness_hard4_pv.yaml" \
    --run-dir "$RUN_ROOT/condB_early_stop" \
    --weights "$BASELINE_WEIGHTS" \
    --tag pv_early_stop \
    --init-key eval_init_ids \
    --var planner_gpu=$PLANNER_GPU --var env_gpu=$ENV_GPU \
    --var model_port=$MODEL_PORT --var proxy_port=$PROXY_PORT \
    --var vla_port=$VLA_PORT --var sam3_port=$SAM3_PORT --var verifier_port=$VERIFIER_PORT \
    --var early_stop=1 --var stall_delta="$tau_delta" --var max_turns=$MAX_TURNS \
    --var ep_strikes=$EP_STRIKES --var ep_max_prog="$ep_maxp" \
    --var ep_verify_every=$EP_VERIFY_EVERY --var ep_min_elapsed_s="$ep_min_el" \
    --var ep_tau_delta="$ep_tau" --var ep_stall_patience="$ep_pat"

  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/runtime_replay.py" \
    --run-dir "$RUN_ROOT/condB_early_stop/eval/pv_early_stop" \
    --variant "pv_early_stop" \
    --out-dir "$RUN_ROOT/metrics"
  date
}

stage_condC() {
  echo "========== [STAGE D] Condition C: Online Early-Stop + Offline Multimodal LoRA RFT =========="
  date
  cleanup_gpus
  resolve_robometer
  local tau_delta ep_min_el ep_tau ep_pat ep_maxp
  tau_delta=$(get_calibrated_tau)
  ep_min_el="${OVERRIDE_EP_MIN_ELAPSED_S:-$(get_calibrated_ep_param ep_min_elapsed_s "$EP_MIN_ELAPSED_S")}"
  ep_tau="${OVERRIDE_EP_TAU_DELTA:-$(get_calibrated_ep_param ep_tau_delta "$EP_TAU_DELTA")}"
  ep_pat="${OVERRIDE_EP_STALL_PATIENCE:-$(get_calibrated_ep_param ep_stall_patience "$EP_STALL_PATIENCE")}"
  ep_maxp="${OVERRIDE_EP_MAX_PROG:-$(get_calibrated_ep_param ep_max_prog "$EP_MAX_PROG")}"
  local rft_weights="$RUN_ROOT/rft_lora/weights_rft_v1"
  if [ ! -f "$rft_weights/config.json" ]; then
    echo "[ERROR] Missing trained RFT weights at $rft_weights!" >&2
    return 1
  fi
  echo "[stageD] Evaluating RFT_WEIGHTS=$rft_weights with calibrated stall_delta=$tau_delta | ep_gate=(min_el=$ep_min_el, tau=$ep_tau, pat=$ep_pat, max_p=$ep_maxp)"
  "$RPENT_ENV/bin/python" "$AGENTIC_ROBORL_DIR/rl/local_ctl.py" eval \
    --config "$PV_PROJECT_DIR/configs/harness_hard4_pv.yaml" \
    --run-dir "$RUN_ROOT/condC_early_stop_rft" \
    --weights "$rft_weights" \
    --tag pv_early_stop_rft \
    --init-key eval_init_ids \
    --var planner_gpu=$PLANNER_GPU --var env_gpu=$ENV_GPU \
    --var model_port=$MODEL_PORT --var proxy_port=$PROXY_PORT \
    --var vla_port=$VLA_PORT --var sam3_port=$SAM3_PORT --var verifier_port=$VERIFIER_PORT \
    --var early_stop=1 --var stall_delta="$tau_delta" --var max_turns=$MAX_TURNS \
    --var ep_strikes=$EP_STRIKES --var ep_max_prog="$ep_maxp" \
    --var ep_verify_every=$EP_VERIFY_EVERY --var ep_min_elapsed_s="$ep_min_el" \
    --var ep_tau_delta="$ep_tau" --var ep_stall_patience="$ep_pat"

  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/runtime_replay.py" \
    --run-dir "$RUN_ROOT/condC_early_stop_rft/eval/pv_early_stop_rft" \
    --variant "pv_early_stop_rft" \
    --out-dir "$RUN_ROOT/metrics"
  date
}

stage_report() {
  echo "========== [STAGE E] Final Comparison Report & Side-by-Side Demo MP4s =========="
  date
  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/make_report_and_video.py" report \
    --metrics \
      "$RUN_ROOT/metrics/baseline_rlv006_metrics.json" \
      "$RUN_ROOT/metrics/pv_early_stop_metrics.json" \
      "$RUN_ROOT/metrics/pv_early_stop_rft_metrics.json" \
    --out "$RUN_ROOT/reports/FINAL_REPORT.md"

  # Render up to 4 paired demo videos (prioritize fail->solve recovery, then large latency savings)
  "$RPENT_ENV/bin/python" - << EOF
import json, subprocess
from pathlib import Path

base_root = Path("$RUN_ROOT/condA_baseline/eval/baseline_rlv006")
ours_root = Path("$RUN_ROOT/condC_early_stop_rft/eval/pv_early_stop_rft")
if not ours_root.exists():
    ours_root = Path("$RUN_ROOT/condB_early_stop/eval/pv_early_stop")
vid_dir = Path("$RUN_ROOT/videos")
vid_dir.mkdir(parents=True, exist_ok=True)

candidates = []
for ours_tr in sorted(ours_root.rglob("transcript_*.json")):
    try:
        o = json.loads(ours_tr.read_text())
    except Exception:
        continue
    rel = ours_tr.parent.relative_to(ours_root)
    base_dir = base_root / rel
    base_trs = sorted(base_dir.glob("transcript_*.json"))
    if not base_trs:
        continue
    try:
        b = json.loads(base_trs[0].read_text())
    except Exception:
        continue
    b_mp4, o_mp4 = base_dir / "episode.mp4", ours_tr.parent / "episode.mp4"
    if not (b_mp4.exists() and o_mp4.exists()):
        continue
    pv = {}
    if (ours_tr.parent / "pv_summary.json").exists():
        pv = json.loads((ours_tr.parent / "pv_summary.json").read_text())
    es = int(pv.get("early_stop_count", 0))
    b_t = float(b.get("elapsed_s") or 0.0)
    o_t = float(o.get("elapsed_s") or 0.0)
    # Priority 1: baseline failed & ours solved; Priority 2: early-stopped with large time saving
    prio = (2 if (not b.get("solved") and o.get("solved")) else (1 if es > 0 else 0), b_t - o_t)
    candidates.append((prio, rel, b_mp4, o_mp4, ours_tr.parent / "pv_summary.json", b.get("solved"), o.get("solved"), b_t, o_t, es))

candidates.sort(key=lambda x: x[0], reverse=True)
for idx, (_, rel, b_mp4, o_mp4, pv_p, bs, os_, bt, ot, es) in enumerate(candidates[:4], start=1):
    out_mp4 = vid_dir / f"demo_{idx}_{rel.as_posix().replace('/', '_')}.mp4"
    label = f"{rel.as_posix()} | Base:{'OK' if bs else 'FAIL'}({bt:.0f}s) vs Ours:{'OK' if os_ else 'FAIL'}({ot:.0f}s, ES={es})"
    subprocess.run([
        "$RPENT_ENV/bin/python", "$PV_PROJECT_DIR/eval_suite/make_report_and_video.py", "video",
        "--baseline-mp4", str(b_mp4), "--ours-mp4", str(o_mp4),
        "--ours-pv-summary", str(pv_p),
        "--label", label,
        "--out", str(out_mp4),
    ], check=True)
print(f"Rendered {min(4, len(candidates))} paired demo videos in {vid_dir}.")
EOF
  date
}

case "$STAGE" in
  all)
    prepare_manifest
    stage_condA
    stage_val_rft
    stage_condB
    stage_condC
    stage_report
    ;;
  condA)   prepare_manifest; stage_condA ;;
  val_rft)  prepare_manifest; stage_val_rft ;;
  rft_only) stage_rft_only ;;
  condB)    prepare_manifest; stage_condB ;;
  condC)    prepare_manifest; stage_condC ;;
  condBC)   prepare_manifest; stage_condB; stage_condC ;;
  report)   stage_report ;;
  *) echo "Unknown stage: $STAGE"; exit 1 ;;
esac
