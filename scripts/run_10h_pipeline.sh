#!/usr/bin/env bash
# ==============================================================================
# Master 10-Hour 2xL40S GPU Orchestrator: Process-Verified AgenticRoboRL + RPent
# ==============================================================================
# Resumable stage-by-stage execution designed for 2 x L40S (48GB each, no NVLink).
# Usage:
#   bash run_10h_pipeline.sh all        # Run full 10-hour pipeline (Hours 0.0 -> 10.0)
#   bash run_10h_pipeline.sh stage1     # Hour 0.0-1.5: Direct + Fixed + Baseline rl-v006
#   bash run_10h_pipeline.sh stage2     # Hour 1.5-3.2: Rollout exploration + Verifier calibration
#   bash run_10h_pipeline.sh stage3     # Hour 3.2-6.2: Process-Verified Multi-turn LoRA RL (or RFT fallback)
#   bash run_10h_pipeline.sh stage4     # Hour 6.2-8.5: Ours eval + 3 core ablations
#   bash run_10h_pipeline.sh stage5     # Hour 8.5-10.0: Report tables + side-by-side Demo MP4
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
export ROBOMETER_CHECKPOINT=$DATA_DIR/models/robometer-4b-fft-libero
export ROBOMETER_LORA_PATH=""
export RPENT_MEMORY_DIR=$DATA_DIR/datasets/RPent-memory
export BASELINE_WEIGHTS=$DATA_DIR/models/AgenticRoboRL-Qwen3.5-9B/rl-v006

RUN_ROOT=$DATA_DIR/outputs/pv_agent_10h
mkdir -p "$RUN_ROOT"/{logs,metrics,reports,videos,verifier_cal,rl_pv_run}

# Ensure AgenticRoboRL can discover our custom `rpent_libero_pv` adapter
ln -sf "$PV_PROJECT_DIR/rl_pv/adapter_pv.py" "$AGENTIC_ROBORL_DIR/rl/adapters/rpent_libero_pv.py"

STAGE="${1:-all}"
PLANNER_GPU=0
ENV_GPU=1
MODEL_PORT=18100
PROXY_PORT=18200
VLA_PORT=18300
SAM3_PORT=18400
VERIFIER_PORT=18500

wait_http() {
  local name="$1" url="$2" max_s="${3:-600}"
  echo "[wait] Waiting for $name at $url (timeout ${max_s}s)..."
  for ((i=0; i<max_s; i+=2)); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      echo "[wait] $name ready after ${i}s."
      return 0
    fi
    sleep 2
  done
  echo "[ERROR] $name did not become ready in ${max_s}s!" >&2
  return 1
}

wait_tcp() {
  local name="$1" port="$2" pid="$3" max_s="${4:-240}"
  echo "[wait] Waiting for $name TCP 127.0.0.1:$port (pid=$pid, timeout ${max_s}s)..."
  for ((i=0; i<max_s; i+=2)); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] $name (pid=$pid) exited unexpectedly!" >&2
      return 1
    fi
    if "$RPENT_ENV/bin/python" -c "import socket; s=socket.create_connection(('127.0.0.1', $port), 1.0); s.close()" 2>/dev/null; then
      echo "[wait] $name TCP ready after ${i}s."
      return 0
    fi
    sleep 2
  done
  echo "[ERROR] $name TCP port $port not ready in ${max_s}s!" >&2
  return 1
}

get_calibrated_tau() {
  local cal_json="$RUN_ROOT/verifier_cal/calibrated_tau.json"
  if [ -f "$cal_json" ]; then
    "$RPENT_ENV/bin/python" -c "import json; print(json.load(open('$cal_json')).get('tau_stall_delta', 0.02))" 2>/dev/null || echo "0.02"
  else
    echo "0.02"
  fi
}

EVAL_MANIFEST="${EVAL_MANIFEST:-$PV_PROJECT_DIR/configs/eval_manifest_200.json}"
RL_ROUNDS="${RL_ROUNDS:-2}"
RL_GROUPS="${RL_GROUPS:-12}"
ABLATION_SHARD="${ABLATION_SHARD:-0/2}"
MAIN_SHARD="${MAIN_SHARD:-}"
VAL_SHARD="${VAL_SHARD:-0/4}"

stage_preflight() {
  bash "$PV_PROJECT_DIR/scripts/preflight_check.sh"
  if ! nvidia-smi -L >/dev/null 2>&1; then
    echo "[ERROR] No GPUs detected! Switch Zhichuan Cloud to 2xL40S first." >&2
    exit 1
  fi
}

stage1_baselines() {
  echo "========== [STAGE 1 | Hour 0.0-1.5] Baselines: Direct Pi0.5, Fixed Pipeline, Official rl-v006 =========="
  # 1A. Start Pi0.5 + SAM3 on GPU 1 for Direct & Fixed baselines
  PI05_CHECKPOINT_PATH="$PI05_CHECKPOINT" "$RPENT_ENV/bin/python" -m rpent.robots.components.pi05_vla_server \
    --transport http --host 127.0.0.1 --port "$VLA_PORT" --cuda-device "$ENV_GPU" \
    > "$RUN_ROOT/logs/stage1_pi05.log" 2>&1 &
  PID_VLA=$!
  SAM3_CHECKPOINT_PATH="$SAM3_CHECKPOINT" "$RPENT_ENV/bin/python" -m rpent.robots.components.sam3_server \
    --transport http --host 127.0.0.1 --port "$SAM3_PORT" --cuda-device "$ENV_GPU" \
    > "$RUN_ROOT/logs/stage1_sam3.log" 2>&1 &
  PID_SAM=$!
  trap 'kill $PID_VLA $PID_SAM 2>/dev/null || true' RETURN

  wait_tcp "pi05" "$VLA_PORT" "$PID_VLA" 300
  wait_tcp "sam3" "$SAM3_PORT" "$PID_SAM" 300

  PYTHONPATH="$PV_PROJECT_DIR:$RPENT_DIR" "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/run_direct_vla.py" \
    --manifest "$EVAL_MANIFEST" \
    --out-dir "$RUN_ROOT/direct_vla" \
    --vla-endpoint "http://127.0.0.1:$VLA_PORT" \
    --cuda-device "$ENV_GPU"

  PYTHONPATH="$PV_PROJECT_DIR:$RPENT_DIR" "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/run_fixed_pipeline.py" \
    --manifest "$EVAL_MANIFEST" \
    --out-dir "$RUN_ROOT/fixed_pipeline" \
    --vla-endpoint "http://127.0.0.1:$VLA_PORT" \
    --sam3-endpoint "http://127.0.0.1:$SAM3_PORT" \
    --cuda-device "$ENV_GPU"

  kill "$PID_VLA" "$PID_SAM" 2>/dev/null || true
  wait "$PID_VLA" "$PID_SAM" 2>/dev/null || true
  trap - RETURN

  # 1B. Official AgenticRoboRL rl-v006 baseline via local_ctl.py (GPU 0 vLLM, GPU 1 Pi0.5+SAM3+Env)
  local main_shard_args=()
  if [ -n "$MAIN_SHARD" ]; then main_shard_args=(--shard "$MAIN_SHARD"); fi
  "$RPENT_ENV/bin/python" "$AGENTIC_ROBORL_DIR/rl/local_ctl.py" eval \
    --config "$PV_PROJECT_DIR/configs/harness_2xl40s_baseline.yaml" \
    --run-dir "$RUN_ROOT/baseline_rlv006" \
    --weights "$BASELINE_WEIGHTS" \
    --tag baseline_200 \
    --init-key eval_init_ids \
    "${main_shard_args[@]}" \
    --var planner_gpu=$PLANNER_GPU --var env_gpu=$ENV_GPU \
    --var model_port=$MODEL_PORT --var proxy_port=$PROXY_PORT \
    --var vla_port=$VLA_PORT --var sam3_port=$SAM3_PORT

  for pair in "direct_vla:$RUN_ROOT/direct_vla" "fixed_pipeline:$RUN_ROOT/fixed_pipeline" "baseline_rlv006:$RUN_ROOT/baseline_rlv006/eval/baseline_200"; do
    v="${pair%%:*}"; d="${pair#*:}"
    "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/runtime_replay.py" \
      --run-dir "$d" --variant "$v" --out-dir "$RUN_ROOT/metrics"
  done
}

stage2_verifier_calibration() {
  echo "========== [STAGE 2 | Hour 1.5-3.2] Zero-shot PV Check & Verifier Threshold Calibration =========="
  # Collect validation rollouts with PV Verifier enabled (val_init_ids = seeds 45-49, no test leakage!)
  "$RPENT_ENV/bin/python" "$AGENTIC_ROBORL_DIR/rl/local_ctl.py" eval \
    --config "$PV_PROJECT_DIR/configs/harness_2xl40s_pv_ours.yaml" \
    --run-dir "$RUN_ROOT/val_pv_probe" \
    --weights "$BASELINE_WEIGHTS" \
    --tag val_probe \
    --init-key val_init_ids \
    --shard "$VAL_SHARD" \
    --var planner_gpu=$PLANNER_GPU --var env_gpu=$ENV_GPU \
    --var model_port=$MODEL_PORT --var proxy_port=$PROXY_PORT \
    --var vla_port=$VLA_PORT --var sam3_port=$SAM3_PORT --var verifier_port=$VERIFIER_PORT \
    --var early_stop=0 --var stall_delta=0.02 --var memory_mode=none --var disable_replan=0 \
    --var skill_policy=pi05 --var alt_vla_url="" --var max_turns=40

  # Collect clips + calibrate tau* so false-positive early-stop rate <= 5%
  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/verifier/train_verifier_lora.py" collect \
    --roots "$RUN_ROOT/val_pv_probe/eval/val_probe" \
    --out "$RUN_ROOT/verifier_cal/val_clips.jsonl"

  "$RPENT_ENV/bin/python" - << EOF
import json
from pathlib import Path
rows = []
for pv_file in sorted(Path("$RUN_ROOT/val_pv_probe/eval/val_probe").rglob("pv_summary.json")):
    d = json.loads(pv_file.read_text())
    traces = [p for rec in d.get("receipts", []) for p in rec.get("progress_trace", [])]
    if len(traces) >= 2:
        rows.append({"solved": d["solved"], "progress_trace": traces})
out = Path("$RUN_ROOT/verifier_cal/val_scores.jsonl")
out.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
print(f"Prepared {len(rows)} validation progress traces for tau* calibration.")
EOF

  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/verifier/train_verifier_lora.py" calibrate \
    --scores "$RUN_ROOT/verifier_cal/val_scores.jsonl" \
    --out "$RUN_ROOT/verifier_cal/calibrated_tau.json" \
    --max-fp-rate 0.05
  cat "$RUN_ROOT/verifier_cal/calibrated_tau.json"
}

stage3_pv_rl_training() {
  echo "========== [STAGE 3] Process-Verified Multi-Turn LoRA RL (2xL40S) =========="
  local tau_delta
  tau_delta=$(get_calibrated_tau)
  echo "[stage3] Using calibrated stall_delta=$tau_delta | rounds=$RL_ROUNDS groups=$RL_GROUPS"
  # Focus pool on medium/hard tasks (especially Goal & Swap suites with SR in [0.0, 0.85] on val)
  "$RPENT_ENV/bin/python" "$AGENTIC_ROBORL_DIR/rl/local_ctl.py" train \
    --config "$PV_PROJECT_DIR/configs/harness_2xl40s_pv_ours.yaml" \
    --run-dir "$RUN_ROOT/rl_pv_run" \
    --weights "$BASELINE_WEIGHTS" \
    --rounds "$RL_ROUNDS" --groups "$RL_GROUPS" --seed 42 \
    --pool-report "$RUN_ROOT/val_pv_probe/eval/val_probe/report.json" \
    --rate-lo 0.0 --rate-hi 0.85 \
    --var planner_gpu=$PLANNER_GPU --var env_gpu=$ENV_GPU \
    --var model_port=$MODEL_PORT --var proxy_port=$PROXY_PORT \
    --var vla_port=$VLA_PORT --var sam3_port=$SAM3_PORT --var verifier_port=$VERIFIER_PORT \
    --var early_stop=1 --var stall_delta="$tau_delta" --var memory_mode=compact --var disable_replan=0 \
    --var skill_policy=pi05 --var alt_vla_url="" --var max_turns=36

  # Also build & optionally run fallback Memory-Conditioned Recovery RFT dataset from collected rollouts
  "$TRAIN_ENV/bin/python" "$PV_PROJECT_DIR/rl_pv/train_rft_dpo_lora.py" build \
    --roots "$RUN_ROOT/rl_pv_run/rounds" "$RUN_ROOT/val_pv_probe/eval/val_probe" \
    --memory-root "$RPENT_MEMORY_DIR" \
    --out "$RUN_ROOT/rl_pv_run/recovery_rft.jsonl"
}

stage4_eval_and_ablations() {
  echo "========== [STAGE 4] Ours Eval + Full Ablation Matrix =========="
  # Pick latest produced weights from stage 3, or fallback to baseline if stage 3 skipped update
  OURS_WEIGHTS=$(ls -d "$RUN_ROOT/rl_pv_run/weights"/v* 2>/dev/null | sort | tail -n 1 || echo "$BASELINE_WEIGHTS")
  local tau_delta
  tau_delta=$(get_calibrated_tau)
  echo "[stage4] Evaluating OURS_WEIGHTS=$OURS_WEIGHTS with calibrated stall_delta=$tau_delta"

  run_variant() {
    local tag="$1" weights="$2" early_stop="$3" mem="$4" no_replan="$5" shard="$6"
    local shard_args=()
    if [ -n "$shard" ]; then shard_args=(--shard "$shard"); fi
    "$RPENT_ENV/bin/python" "$AGENTIC_ROBORL_DIR/rl/local_ctl.py" eval \
      --config "$PV_PROJECT_DIR/configs/harness_2xl40s_pv_ours.yaml" \
      --run-dir "$RUN_ROOT/eval_$tag" \
      --weights "$weights" \
      --tag "$tag" \
      --init-key eval_init_ids \
      "${shard_args[@]}" \
      --var planner_gpu=$PLANNER_GPU --var env_gpu=$ENV_GPU \
      --var model_port=$MODEL_PORT --var proxy_port=$PROXY_PORT \
      --var vla_port=$VLA_PORT --var sam3_port=$SAM3_PORT --var verifier_port=$VERIFIER_PORT \
      --var early_stop="$early_stop" --var stall_delta="$tau_delta" --var memory_mode="$mem" --var disable_replan="$no_replan" \
      --var skill_policy=pi05 --var alt_vla_url="" --var max_turns=40
    "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/runtime_replay.py" \
      --run-dir "$RUN_ROOT/eval_$tag/eval/$tag" --variant "$tag" --out-dir "$RUN_ROOT/metrics"
  }

  # 4A. Ours full (exact paired manifest)
  run_variant "ours_full" "$OURS_WEIGHTS" 1 compact 0 "$MAIN_SHARD"
  # 4B. Ablation 1: w/o Memory
  run_variant "ablation_wo_memory" "$OURS_WEIGHTS" 1 none 0 "$ABLATION_SHARD"
  # 4C. Ablation 2: w/o Verifier/Early-Stop Feedback
  run_variant "ablation_wo_verifier" "$OURS_WEIGHTS" 0 compact 0 "$ABLATION_SHARD"
  # 4D. Ablation 3: w/o Replanning
  run_variant "ablation_wo_replan" "$OURS_WEIGHTS" 1 compact 1 "$ABLATION_SHARD"
}

stage5_report_and_videos() {
  echo "========== [STAGE 5 | Hour 8.5-10.0] Final Comparison Report & Side-by-Side Demo Videos =========="
  "$RPENT_ENV/bin/python" "$PV_PROJECT_DIR/eval_suite/make_report_and_video.py" report \
    --metrics \
      "$RUN_ROOT/metrics/direct_vla_metrics.json" \
      "$RUN_ROOT/metrics/fixed_pipeline_metrics.json" \
      "$RUN_ROOT/metrics/baseline_rlv006_metrics.json" \
      "$RUN_ROOT/metrics/ours_full_metrics.json" \
      "$RUN_ROOT/metrics/ablation_wo_memory_metrics.json" \
      "$RUN_ROOT/metrics/ablation_wo_verifier_metrics.json" \
      "$RUN_ROOT/metrics/ablation_wo_replan_metrics.json" \
    --out "$RUN_ROOT/reports/FINAL_REPORT.md"

  # Auto-discover paired failure->success episodes for interview Demo MP4s
  "$RPENT_ENV/bin/python" - << EOF
import json, subprocess
from pathlib import Path

base_root = Path("$RUN_ROOT/baseline_rlv006/eval/baseline_200")
ours_root = Path("$RUN_ROOT/eval_ours_full/eval/ours_full")
vid_dir = Path("$RUN_ROOT/videos")
vid_dir.mkdir(parents=True, exist_ok=True)

found = 0
for ours_tr in sorted(ours_root.rglob("transcript_*.json")):
    if found >= 4:
        break
    try:
        o = json.loads(ours_tr.read_text())
    except Exception:
        continue
    if not o.get("solved"):
        continue
    rel = ours_tr.parent.relative_to(ours_root)
    base_dir = base_root / rel
    base_trs = sorted(base_dir.glob("transcript_*.json"))
    if not base_trs:
        continue
    b = json.loads(base_trs[0].read_text())
    if b.get("solved"):
        continue
    b_mp4, o_mp4 = base_dir / "episode.mp4", ours_tr.parent / "episode.mp4"
    if b_mp4.exists() and o_mp4.exists():
        found += 1
        out_mp4 = vid_dir / f"demo_{found}_{rel.as_posix().replace('/', '_')}.mp4"
        subprocess.run([
            "$RPENT_ENV/bin/python", "$PV_PROJECT_DIR/eval_suite/make_report_and_video.py", "video",
            "--baseline-mp4", str(b_mp4), "--ours-mp4", str(o_mp4),
            "--ours-pv-summary", str(ours_tr.parent / "pv_summary.json"),
            "--label", f"LIBERO-PRO {rel.as_posix()}",
            "--out", str(out_mp4),
        ], check=True)
print(f"Rendered {found} paired fail->recover demo videos in {vid_dir}.")
EOF
}

case "$STAGE" in
  all)
    stage_preflight
    stage1_baselines
    stage2_verifier_calibration
    stage3_pv_rl_training
    stage4_eval_and_ablations
    stage5_report_and_videos
    ;;
  preflight) stage_preflight ;;
  stage1)    stage_preflight; stage1_baselines ;;
  stage2)    stage_preflight; stage2_verifier_calibration ;;
  stage3)    stage_preflight; stage3_pv_rl_training ;;
  stage4)    stage_preflight; stage4_eval_and_ablations ;;
  stage5)    stage5_report_and_videos ;;
  *) echo "Unknown stage: $STAGE"; exit 1 ;;
esac
