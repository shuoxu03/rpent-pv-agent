#!/usr/bin/env bash
# V3 Flagship Modular Stage Runner on 2xL40S (clean GPU cleanup, resumable per stage, zero leakage)
# Usage: bash scripts/run_v3_stage.sh <stage> [extra args...]
# Stages:
#   cleanup
#   condA_wave1        (39 unseen locked test eps, seed 3, official 100-turn / 32768-tok / 7200s baseline)
#   condA_full         (all 117 unseen locked test eps, seeds 3..5, skips already-completed wave1!)
#   collect_val        (78 disjoint val eps, seeds 45..46, proxy + Robometer logging, early_stop=0)
#   collect_train      (156 disjoint train eps, seeds 11..14, proxy + Robometer logging, early_stop=0)
#   calibrate_val      (Tier-1 & Tier-2 EMA calibration + ROC-AUC + Pareto frontier on disjoint val ONLY)
#   train_kl_rft       (2xL40S BF16 KL-Anchored LoRA RFT on disjoint train_init_ids)
#   train_offline_ppo  (2xL40S BF16 Process-Verified Offline LoRA Dual-Clip PPO on disjoint train_init_ids)
#   val_select <tag> <weights_dir>  (Evaluate candidate checkpoint on 39-ep disjoint val seed 45)
#   condB_full         (all 117 unseen locked test eps, seeds 3..5, frozen val-calibrated Tier-2 EMA + 3-rule)
#   condC_full <weights_dir> (all 117 unseen locked test eps, seeds 3..5, val-selected KL-LoRA checkpoint)
#   finalize           (metrics, paired bootstrap/McNemar/permutation stats, 5 figures, real-curve videos, report)
set -euo pipefail

export RPENT_DIR=/root/rivermind-data/workspace/RPent-f70d720
export AGENTIC_ROBORL_DIR=/root/rivermind-data/workspace/AgenticRoboRL
export PV_PROJECT_DIR=/root/rivermind-data/workspace/rpent-pv-agent
export RPENT_ENV=/root/rivermind-data/envs/rpent
export PLANNER_ENV=/root/rivermind-data/envs/planner
export TRAIN_ENV=/root/rivermind-data/envs/train
export VERIFIER_ENV=/root/rivermind-data/envs/verifier
export PI05_CHECKPOINT=/root/rivermind-data/models/RLinf-Pi05-LIBERO-130-fullshot-SFT
export SAM3_CHECKPOINT=/root/rivermind-data/models/sam3/sam3.pt
export ROBOMETER_CHECKPOINT=/root/rivermind-data/models/robometer-4b-fft-libero
export BASE_WEIGHTS=/root/rivermind-data/models/AgenticRoboRL-Qwen3.5-9B/rl-v006
export V3_OUT=/root/rivermind-data/outputs/pv_v3_flagship
export HF_HOME=/root/rivermind-data/cache/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export USE_HUB_KERNELS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$V3_OUT/logs" "$V3_OUT/verifier_cal" "$V3_OUT/lora_runs" "$V3_OUT/metrics" "$V3_OUT/figures" "$V3_OUT/videos" "$V3_OUT/reports"

cleanup_gpus() {
  echo "[cleanup] Killing any leftover GPU / vLLM / verifier / rpent processes..."
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "robometer_service.py" 2>/dev/null || true
  pkill -f "pi05_vla_server" 2>/dev/null || true
  pkill -f "sam3_server" 2>/dev/null || true
  pkill -f "rl/proxy.py" 2>/dev/null || true
  sleep 2
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u); do
    if [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]]; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  done
  sleep 2
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
}

load_frozen_gate() {
  local gjson="$V3_OUT/verifier_cal/calibrated_episode_gate.json"
  local tjson="$V3_OUT/verifier_cal/calibrated_tau.json"
  if [[ -f "$gjson" ]]; then
    EP_MIN_ELAPSED_S=$($RPENT_ENV/bin/python -c "import json; d=json.load(open('$gjson')); print(d.get('ep_min_elapsed_s', 240.0))")
    EP_LONG_BONUS_S=$($RPENT_ENV/bin/python -c "import json; d=json.load(open('$gjson')); print(d.get('ep_long_bonus_s', 90.0))")
    EP_TAU_DELTA=$($RPENT_ENV/bin/python -c "import json; d=json.load(open('$gjson')); print(d.get('ep_tau_delta', 0.025))")
    EP_STALL_PATIENCE=$($RPENT_ENV/bin/python -c "import json; d=json.load(open('$gjson')); print(d.get('ep_stall_patience', 3))")
    EP_MAX_PROG=$($RPENT_ENV/bin/python -c "import json; d=json.load(open('$gjson')); print(d.get('ep_max_prog', 0.58))")
  else
    EP_MIN_ELAPSED_S=240.0; EP_LONG_BONUS_S=90.0; EP_TAU_DELTA=0.025; EP_STALL_PATIENCE=3; EP_MAX_PROG=0.58
  fi
  if [[ -f "$tjson" ]]; then
    STALL_DELTA=$($RPENT_ENV/bin/python -c "import json; d=json.load(open('$tjson')); print(d.get('tau_stall_delta', 0.02))")
  else
    STALL_DELTA=0.02
  fi
  echo "[gate] FROZEN val-calibrated params: stall_delta=$STALL_DELTA ep_min_elapsed_s=$EP_MIN_ELAPSED_S ep_long_bonus_s=$EP_LONG_BONUS_S ep_tau_delta=$EP_TAU_DELTA ep_stall_patience=$EP_STALL_PATIENCE ep_max_prog=$EP_MAX_PROG"
}

STAGE="${1:-}"
shift || true

case "$STAGE" in
  cleanup)
    cleanup_gpus
    ;;

  condA_wave1)
    # Run seed 3 (39 unseen eps) first to verify official paper-protocol baseline SR alignment!
    cleanup_gpus
    python3 - << "PY"
import json
src = "/root/rivermind-data/workspace/rpent-pv-agent/configs/v3_tasks_hard4.jsonl"
dst = "/root/rivermind-data/workspace/rpent-pv-agent/configs/v3_tasks_hard4_wave1.jsonl"
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        if not line.strip(): continue
        r = json.loads(line)
        r["eval_init_ids"] = [r["eval_init_ids"][0]]  # seed 3 only (39 eps)
        fo.write(json.dumps(r) + "\n")
print("Wrote wave1 tasks (39 eps, seed 3)")
PY
    sed 's|tasks: v3_tasks_hard4.jsonl|tasks: /root/rivermind-data/workspace/rpent-pv-agent/configs/v3_tasks_hard4_wave1.jsonl|' \
      "$PV_PROJECT_DIR/configs/harness_v3_baseline.yaml" > "$V3_OUT/harness_v3_baseline_wave1.yaml"
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$V3_OUT/harness_v3_baseline_wave1.yaml" \
      --run-dir "$V3_OUT/condA_baseline" \
      --weights "$BASE_WEIGHTS" \
      --tag baseline_rlv006 \
      --init-key eval_init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400
    ;;

  condA_full)
    cleanup_gpus
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$PV_PROJECT_DIR/configs/harness_v3_baseline.yaml" \
      --run-dir "$V3_OUT/condA_baseline" \
      --weights "$BASE_WEIGHTS" \
      --tag baseline_rlv006 \
      --init-key eval_init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400
    ;;

  collect_val)
    # 39 disjoint calibration episodes (seed 45 across all 39 valid Hard-4 tasks, ZERO overlap with train/val_select/test)
    cleanup_gpus
    python3 - << "PY"
import json
src = "/root/rivermind-data/workspace/rpent-pv-agent/configs/v3_tasks_hard4.jsonl"
dst = "/root/rivermind-data/outputs/pv_v3_flagship/val_cal_seed45_tasks.jsonl"
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        if not line.strip(): continue
        r = json.loads(line)
        r["val_init_ids"] = [45]
        fo.write(json.dumps(r) + "\n")
print("Wrote val_cal_seed45_tasks.jsonl (39 eps, seed 45)")
PY
    sed 's|tasks: v3_tasks_hard4.jsonl|tasks: /root/rivermind-data/outputs/pv_v3_flagship/val_cal_seed45_tasks.jsonl|' \
      "$PV_PROJECT_DIR/configs/harness_v3_proxy_collect.yaml" > "$V3_OUT/harness_v3_val_cal.yaml"
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$V3_OUT/harness_v3_val_cal.yaml" \
      --run-dir "$V3_OUT/val_proxy_pool" \
      --weights "$BASE_WEIGHTS" \
      --tag val_collect \
      --init-key val_init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400 --var verifier_port=18500 \
      --var collect_timeout_s=2100
    ;;

  collect_train)
    cleanup_gpus
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$PV_PROJECT_DIR/configs/harness_v3_proxy_collect.yaml" \
      --run-dir "$V3_OUT/train_proxy_pool" \
      --weights "$BASE_WEIGHTS" \
      --tag train_collect \
      --init-key init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400 --var verifier_port=18500 \
      --var collect_timeout_s=1500
    ;;

  collect_train_dual_gpu)
    # High-throughput 2xL40S sharded disjoint train collector (NO Robometer needed -> GPU 1 hosts 2nd vLLM!)
    # Shard 0 on GPU 0 (8-par, 39.3 GB vLLM) + Shard 1 on GPU 1 (4-par, 22.6 GB vLLM alongside pi05+sam3).
    # Strictly uses disjoint init_ids [11, 12] (78 eps = 39 tasks x 2 seeds, ZERO overlap with val/test!).
    # 2 seeds per task provides genuine Leave-One-Out (+/-) task groups for Offline Dual-Clip PPO!
    cleanup_gpus
    python3 - << "PY"
import json
src = "/root/rivermind-data/workspace/rpent-pv-agent/configs/v3_tasks_hard4.jsonl"
s0 = "/root/rivermind-data/outputs/pv_v3_flagship/train_tasks_shard0.jsonl"
s1 = "/root/rivermind-data/outputs/pv_v3_flagship/train_tasks_shard1.jsonl"
rows = [json.loads(l) for l in open(src) if l.strip()]
for r in rows:
    r["init_ids"] = [11, 12]
# Load-balanced 27 tasks (54 eps, 6.75 waves @ 8-par) on GPU 0 + 12 tasks (24 eps, 6.0 waves @ 4-par) on GPU 1
r0, r1 = [], []
for i, r in enumerate(rows):
    if len(r1) < 12 and (i % 3 == 2):
        r1.append(r)
    else:
        r0.append(r)
open(s0, "w").write("\n".join(json.dumps(x) for x in r0) + "\n")
open(s1, "w").write("\n".join(json.dumps(x) for x in r1) + "\n")
print(f"Split train shards: shard0={len(r0)} tasks ({len(r0)*2} eps, GPU 0 8-par), shard1={len(r1)} tasks ({len(r1)*2} eps, GPU 1 4-par), total={(len(r0)+len(r1))*2} eps")
PY
    cat << "YAML" > "$V3_OUT/harness_train_shard0.yaml"
name: v3_train_shard0
adapter: rpent_libero
tasks: /root/rivermind-data/outputs/pv_v3_flagship/train_tasks_shard0.jsonl
group_size: 2
episodes_parallel: 8
proxy_port: "{proxy_port}"
model:
  url: http://127.0.0.1:{model_port}
  serve_cmd: >-
    CUDA_VISIBLE_DEVICES=0 $PLANNER_ENV/bin/vllm serve {weights} --served-model-name {weights}
    --host 127.0.0.1 --port {model_port} --tensor-parallel-size 1 --quantization fp8
    --max-model-len 131072 --max-num-seqs 8 --gpu-memory-utilization 0.80
    --limit-mm-per-prompt.video 0 --limit-mm-per-prompt.image 128
    --enable-prefix-caching --enable-auto-tool-choice --generation-config auto
    --tool-call-parser qwen3_coder --reasoning-parser qwen3
  ready_timeout_s: 1200
services:
  - name: pi05
    cmd: >-
      PI05_CHECKPOINT_PATH=$PI05_CHECKPOINT $RPENT_ENV/bin/python -m rpent.robots.components.pi05_vla_server
      --transport http --host 127.0.0.1 --port {vla_port} --cuda-device 1
    ready_timeout_s: 900
  - name: sam3
    cmd: >-
      SAM3_CHECKPOINT_PATH=$SAM3_CHECKPOINT $RPENT_ENV/bin/python -m rpent.robots.components.sam3_server
      --transport http --host 127.0.0.1 --port {sam3_port} --cuda-device 1
    ready_timeout_s: 900
episode:
  dir: "local/{suite}/task_{task:02d}/seed_{init_id:03d}/attempt_{attempt:02d}"
  cwd: $RPENT_DIR
  timeout_s: 1800
  env: {MUJOCO_GL: egl, PYOPENGL_PLATFORM: egl, OPENAI_API_KEY: EMPTY}
  cmd: >-
    $RPENT_ENV/bin/python -m rpent.cli.main --robot libero --libero-type pro
    --suite {suite} --task {task} --seed {init_id} --output-dir {episode_dir} --cuda-device 0
    --base-url {model_url}
    --vla-endpoint http://127.0.0.1:{vla_port} --sam3-endpoint http://127.0.0.1:{sam3_port}
    --planner api --model openai-chat:{weights} --knowledge-profile proven
    --no-send-back-thinking --reasoning-effort low
    --max-turns 70 --max-tokens 32768 --planner-timeout-s 1140
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --generation-seed 3407
eval:
  direct: false
  cmd: >-
    $RPENT_ENV/bin/python -m rpent.cli.main --robot libero --libero-type pro
    --suite {suite} --task {task} --seed {init_id} --output-dir {episode_dir} --cuda-device 0
    --base-url {model_url}
    --vla-endpoint http://127.0.0.1:{vla_port} --sam3-endpoint http://127.0.0.1:{sam3_port}
    --planner api --model openai-chat:{weights} --knowledge-profile proven
    --no-send-back-thinking --reasoning-effort low
    --max-turns 70 --max-tokens 32768 --planner-timeout-s 1140
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --generation-seed 3407
YAML
    cat << "YAML" > "$V3_OUT/harness_train_shard1.yaml"
name: v3_train_shard1
adapter: rpent_libero
tasks: /root/rivermind-data/outputs/pv_v3_flagship/train_tasks_shard1.jsonl
group_size: 2
episodes_parallel: 4
proxy_port: "{proxy_port}"
model:
  url: http://127.0.0.1:{model_port}
  serve_cmd: >-
    CUDA_VISIBLE_DEVICES=1 $PLANNER_ENV/bin/vllm serve {weights} --served-model-name {weights}
    --host 127.0.0.1 --port {model_port} --tensor-parallel-size 1 --quantization fp8
    --max-model-len 98304 --max-num-seqs 4 --gpu-memory-utilization 0.46
    --limit-mm-per-prompt.video 0 --limit-mm-per-prompt.image 96
    --enable-prefix-caching --enable-auto-tool-choice --generation-config auto
    --tool-call-parser qwen3_coder --reasoning-parser qwen3
  ready_timeout_s: 1200
services: []
episode:
  dir: "local/{suite}/task_{task:02d}/seed_{init_id:03d}/attempt_{attempt:02d}"
  cwd: $RPENT_DIR
  timeout_s: 1800
  env: {MUJOCO_GL: egl, PYOPENGL_PLATFORM: egl, OPENAI_API_KEY: EMPTY}
  cmd: >-
    $RPENT_ENV/bin/python -m rpent.cli.main --robot libero --libero-type pro
    --suite {suite} --task {task} --seed {init_id} --output-dir {episode_dir} --cuda-device 1
    --base-url {model_url}
    --vla-endpoint http://127.0.0.1:18300 --sam3-endpoint http://127.0.0.1:18400
    --planner api --model openai-chat:{weights} --knowledge-profile proven
    --no-send-back-thinking --reasoning-effort low
    --max-turns 70 --max-tokens 32768 --planner-timeout-s 1140
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --generation-seed 3407
eval:
  direct: false
  cmd: >-
    $RPENT_ENV/bin/python -m rpent.cli.main --robot libero --libero-type pro
    --suite {suite} --task {task} --seed {init_id} --output-dir {episode_dir} --cuda-device 1
    --base-url {model_url}
    --vla-endpoint http://127.0.0.1:18300 --sam3-endpoint http://127.0.0.1:18400
    --planner api --model openai-chat:{weights} --knowledge-profile proven
    --no-send-back-thinking --reasoning-effort low
    --max-turns 70 --max-tokens 32768 --planner-timeout-s 1140
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --generation-seed 3407
YAML
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$V3_OUT/harness_train_shard0.yaml" \
      --run-dir "$V3_OUT/train_proxy_pool/shard0" \
      --weights "$BASE_WEIGHTS" \
      --tag train_s0 \
      --init-key init_ids \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400 \
      > "$V3_OUT/logs/train_shard0.log" 2>&1 &
    PID0=$!
    echo "[dual_train] Waiting for pi05 (18300) and sam3 (18400) before starting Shard 1 on GPU 1..."
    for i in $(seq 1 240); do
      if python3 -c "import socket; [socket.create_connection(('127.0.0.1', p), timeout=1).close() for p in (18300, 18400)]" 2>/dev/null; then
        echo "[dual_train] pi05 and sam3 listening after ${i}x2s! Sleeping 10s then launching Shard 1 on GPU 1..."
        sleep 10
        break
      fi
      sleep 2
    done
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$V3_OUT/harness_train_shard1.yaml" \
      --run-dir "$V3_OUT/train_proxy_pool/shard1" \
      --weights "$BASE_WEIGHTS" \
      --tag train_s1 \
      --init-key init_ids \
      --var model_port=18101 --var proxy_port=18201 \
      > "$V3_OUT/logs/train_shard1.log" 2>&1 &
    PID1=$!
    wait $PID0 || true
    wait $PID1 || true
    echo "[dual_train] Both shards completed."
    ;;

  calibrate_val)
    cd "$PV_PROJECT_DIR"
    $RPENT_ENV/bin/python - << "PY"
import json, pathlib
root = pathlib.Path("/root/rivermind-data/outputs/pv_v3_flagship/val_proxy_pool")
out_scores = pathlib.Path("/root/rivermind-data/outputs/pv_v3_flagship/verifier_cal/val_scores.jsonl")
out_traces = pathlib.Path("/root/rivermind-data/outputs/pv_v3_flagship/verifier_cal/val_episode_traces.jsonl")
skill_rows, ep_rows = [], []
for tr_p in sorted(root.rglob("transcript_*.json")):
    ep = tr_p.parent
    pv_p = ep / "pv_summary.json"
    if not pv_p.exists(): continue
    tr = json.loads(tr_p.read_text())
    pv = json.loads(pv_p.read_text())
    ep_rows.append({
        "episode_dir": str(ep),
        "suite": tr.get("suite", ""),
        "task": tr.get("task", 0),
        "seed": tr.get("seed", 0),
        "solved": bool(tr.get("solved", False)),
        "elapsed_s": float(tr.get("elapsed_s") or 0.0),
        "episode_progress_trace": pv.get("episode_progress_trace") or [],
    })
    for r in pv.get("receipts") or []:
        pt = r.get("progress_trace") or []
        if len(pt) >= 2:
            skill_rows.append({"solved": bool(r.get("success", False)), "progress_trace": pt})
out_scores.write_text("\n".join(json.dumps(x) for x in skill_rows) + "\n")
out_traces.write_text("\n".join(json.dumps(x) for x in ep_rows) + "\n")
print(f"Extracted {len(ep_rows)} val episodes and {len(skill_rows)} skill traces")
PY
    $RPENT_ENV/bin/python verifier/train_verifier_lora.py calibrate \
      --scores "$V3_OUT/verifier_cal/val_scores.jsonl" \
      --out "$V3_OUT/verifier_cal/calibrated_tau.json" --max-fp-rate 0.05
    $RPENT_ENV/bin/python verifier/train_verifier_lora.py calibrate-episode \
      --traces "$V3_OUT/verifier_cal/val_episode_traces.jsonl" \
      --out "$V3_OUT/verifier_cal/calibrated_episode_gate.json" --max-fp-rate 0.05
    ;;

  train_kl_rft)
    cleanup_gpus
    export HF_HUB_OFFLINE=1
    cd "$PV_PROJECT_DIR"
    # Build training turns strictly from disjoint train_proxy_pool (seed 11);
    # build held-out val monitoring turns strictly from disjoint val_proxy_pool (seed 45)
    $TRAIN_ENV/bin/python rl_pv/train_rft_dpo_lora.py build \
      --roots "$V3_OUT/train_proxy_pool" \
      --out "$V3_OUT/lora_runs/kl_rft_samples.jsonl" \
      --mode kl_rft --max-turns-per-ep 18 --max-total-tokens 37000 --val-frac 0.0
    $TRAIN_ENV/bin/python rl_pv/train_rft_dpo_lora.py build \
      --roots "$V3_OUT/val_proxy_pool" \
      --out "$V3_OUT/lora_runs/kl_rft_heldout_val.jsonl" \
      --mode kl_rft --max-turns-per-ep 8 --max-total-tokens 37000 --val-frac 0.0
    $TRAIN_ENV/bin/torchrun --nproc_per_node 2 rl_pv/train_rft_dpo_lora.py train \
      --dataset "$V3_OUT/lora_runs/kl_rft_samples.jsonl" \
      --val-dataset "$V3_OUT/lora_runs/kl_rft_heldout_val.jsonl" \
      --model-path "$BASE_WEIGHTS" \
      --output-dir "$V3_OUT/lora_runs/weights_kl_rft" \
      --mode kl_rft --kl-beta 0.10 --lr 5e-6 --lora-r 16 --lora-alpha 32 \
      --epochs 2 --global-batch 16 --ce-chunk 512 --max-steps 50 --max-train-tokens 37000 --eval-every 10
    ;;

  train_offline_ppo)
    cleanup_gpus
    export HF_HUB_OFFLINE=1
    cd "$PV_PROJECT_DIR"
    $TRAIN_ENV/bin/python rl_pv/train_rft_dpo_lora.py build \
      --roots "$V3_OUT/train_proxy_pool" \
      --out "$V3_OUT/lora_runs/offline_ppo_samples.jsonl" \
      --mode offline_ppo --max-turns-per-ep 14 --max-total-tokens 37000 --val-frac 0.0
    if [[ ! -f "$V3_OUT/lora_runs/kl_rft_heldout_val.jsonl" ]]; then
      $TRAIN_ENV/bin/python rl_pv/train_rft_dpo_lora.py build \
        --roots "$V3_OUT/val_proxy_pool" \
        --out "$V3_OUT/lora_runs/kl_rft_heldout_val.jsonl" \
        --mode kl_rft --max-turns-per-ep 8 --max-total-tokens 37000 --val-frac 0.0
    fi
    $TRAIN_ENV/bin/torchrun --nproc_per_node 2 rl_pv/train_rft_dpo_lora.py train \
      --dataset "$V3_OUT/lora_runs/offline_ppo_samples.jsonl" \
      --val-dataset "$V3_OUT/lora_runs/kl_rft_heldout_val.jsonl" \
      --model-path "$BASE_WEIGHTS" \
      --output-dir "$V3_OUT/lora_runs/weights_offline_ppo" \
      --mode offline_ppo --kl-beta 0.06 --clip-eps 0.2 --tis-cap 2.0 --lr 5e-6 --lora-r 16 --lora-alpha 32 \
      --epochs 2 --global-batch 16 --ce-chunk 512 --max-steps 55 --max-train-tokens 37000 --eval-every 10
    ;;

  val_select)
    # Held-out checkpoint selection on 16 balanced unseen val episodes (seed 46: 4 tasks/suite x 4 suites)
    # Strictly disjoint from train [11, 12], val_cal [45], and locked test [3, 4, 5]!
    TAG="${1:?need tag}"
    WDIR="${2:?need weights_dir}"
    cleanup_gpus
    load_frozen_gate
    python3 - << "PY"
import json
src = "/root/rivermind-data/workspace/rpent-pv-agent/configs/v3_tasks_hard4.jsonl"
dst = "/root/rivermind-data/outputs/pv_v3_flagship/val_select_seed46_tasks.jsonl"
keep = {
    "libero_goal_task": {0, 2, 4, 6},
    "libero_goal_swap": {0, 2, 4, 6},
    "libero_10_task":   {0, 1, 4, 6},
    "libero_10_swap":   {0, 2, 4, 6},
}
n = 0
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        if not line.strip(): continue
        r = json.loads(line)
        if r["task"] in keep.get(r["suite"], set()):
            r["val_init_ids"] = [46]
            fo.write(json.dumps(r) + "\n")
            n += 1
print(f"Wrote val_select_seed46_tasks.jsonl ({n} balanced eps, seed 46)")
PY
    sed 's|tasks: v3_tasks_hard4.jsonl|tasks: /root/rivermind-data/outputs/pv_v3_flagship/val_select_seed46_tasks.jsonl|' \
      "$PV_PROJECT_DIR/configs/harness_v3_pv.yaml" > "$V3_OUT/harness_v3_pv_val_select.yaml"
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$V3_OUT/harness_v3_pv_val_select.yaml" \
      --run-dir "$V3_OUT/val_select_$TAG" \
      --weights "$WDIR" \
      --tag "$TAG" \
      --init-key val_init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400 --var verifier_port=18500 \
      --var early_stop=1 --var stall_delta="$STALL_DELTA" \
      --var ep_min_elapsed_s="$EP_MIN_ELAPSED_S" --var ep_long_bonus_s="$EP_LONG_BONUS_S" \
      --var ep_tau_delta="$EP_TAU_DELTA" --var ep_stall_patience="$EP_STALL_PATIENCE" --var ep_max_prog="$EP_MAX_PROG"
    ;;

  condB_wave1)
    # 39 unseen locked test episodes (seed 3, strictly paired 1-to-1 with condA_wave1!)
    cleanup_gpus
    load_frozen_gate
    sed 's|tasks: v3_tasks_hard4.jsonl|tasks: /root/rivermind-data/workspace/rpent-pv-agent/configs/v3_tasks_hard4_wave1.jsonl|' \
      "$PV_PROJECT_DIR/configs/harness_v3_pv.yaml" > "$V3_OUT/harness_v3_pv_wave1.yaml"
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$V3_OUT/harness_v3_pv_wave1.yaml" \
      --run-dir "$V3_OUT/condB_early_stop" \
      --weights "$BASE_WEIGHTS" \
      --tag pv_early_stop \
      --init-key eval_init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400 --var verifier_port=18500 \
      --var early_stop=1 --var stall_delta="$STALL_DELTA" \
      --var ep_min_elapsed_s="$EP_MIN_ELAPSED_S" --var ep_long_bonus_s="$EP_LONG_BONUS_S" \
      --var ep_tau_delta="$EP_TAU_DELTA" --var ep_stall_patience="$EP_STALL_PATIENCE" --var ep_max_prog="$EP_MAX_PROG"
    ;;

  condC_wave1)
    WDIR="${1:?need selected weights_dir}"
    VARIANT="${2:-pv_early_stop_lora_opt}"
    cleanup_gpus
    load_frozen_gate
    sed 's|tasks: v3_tasks_hard4.jsonl|tasks: /root/rivermind-data/workspace/rpent-pv-agent/configs/v3_tasks_hard4_wave1.jsonl|' \
      "$PV_PROJECT_DIR/configs/harness_v3_pv.yaml" > "$V3_OUT/harness_v3_pv_wave1.yaml"
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$V3_OUT/harness_v3_pv_wave1.yaml" \
      --run-dir "$V3_OUT/condC_lora_opt" \
      --weights "$WDIR" \
      --tag "$VARIANT" \
      --init-key eval_init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400 --var verifier_port=18500 \
      --var early_stop=1 --var stall_delta="$STALL_DELTA" \
      --var ep_min_elapsed_s="$EP_MIN_ELAPSED_S" --var ep_long_bonus_s="$EP_LONG_BONUS_S" \
      --var ep_tau_delta="$EP_TAU_DELTA" --var ep_stall_patience="$EP_STALL_PATIENCE" --var ep_max_prog="$EP_MAX_PROG"
    ;;

  condB_full)
    cleanup_gpus
    load_frozen_gate
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$PV_PROJECT_DIR/configs/harness_v3_pv.yaml" \
      --run-dir "$V3_OUT/condB_early_stop" \
      --weights "$BASE_WEIGHTS" \
      --tag pv_early_stop \
      --init-key eval_init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400 --var verifier_port=18500 \
      --var early_stop=1 --var stall_delta="$STALL_DELTA" \
      --var ep_min_elapsed_s="$EP_MIN_ELAPSED_S" --var ep_long_bonus_s="$EP_LONG_BONUS_S" \
      --var ep_tau_delta="$EP_TAU_DELTA" --var ep_stall_patience="$EP_STALL_PATIENCE" --var ep_max_prog="$EP_MAX_PROG"
    ;;

  condC_full)
    WDIR="${1:?need selected weights_dir}"
    VARIANT="${2:-pv_early_stop_lora_opt}"
    cleanup_gpus
    load_frozen_gate
    cd "$AGENTIC_ROBORL_DIR"
    $RPENT_ENV/bin/python rl/local_ctl.py eval \
      --config "$PV_PROJECT_DIR/configs/harness_v3_pv.yaml" \
      --run-dir "$V3_OUT/condC_lora_opt" \
      --weights "$WDIR" \
      --tag "$VARIANT" \
      --init-key eval_init_ids \
      --var planner_gpu=0 --var env_gpu=1 \
      --var model_port=18100 --var proxy_port=18200 --var vla_port=18300 --var sam3_port=18400 --var verifier_port=18500 \
      --var early_stop=1 --var stall_delta="$STALL_DELTA" \
      --var ep_min_elapsed_s="$EP_MIN_ELAPSED_S" --var ep_long_bonus_s="$EP_LONG_BONUS_S" \
      --var ep_tau_delta="$EP_TAU_DELTA" --var ep_stall_patience="$EP_STALL_PATIENCE" --var ep_max_prog="$EP_MAX_PROG"
    ;;

  *)
    echo "Unknown stage: $STAGE"
    exit 1
    ;;
esac
