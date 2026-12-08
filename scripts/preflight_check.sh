#!/usr/bin/env bash
# Pre-GPU & Post-GPU 2xL40S sanity check for Process-Verified AgenticRoboRL + RPent.
set -euo pipefail
source /root/rivermind-data/env_vars.sh

echo "============================================================"
echo "  RPent-PV-Agent Preflight Check ($(date))"
echo "============================================================"

echo "[1/6] Disk Space Check"
df -h / /root/rivermind-data /dev/shm

echo "[2/6] GPU Check"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
  GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
  echo "Detected $GPU_COUNT GPU(s)."
else
  echo "[INFO] No GPU attached (无卡启动 mode). Skipping CUDA runtime checks."
  GPU_COUNT=0
fi

echo "[3/6] Virtual Environments Check"
for env_name in rpent planner train verifier; do
  py="/root/rivermind-data/envs/$env_name/bin/python"
  if [ -x "$py" ]; then
    ver=$("$py" --version 2>&1)
    echo "  [OK] $env_name -> $ver"
  else
    echo "  [MISSING] $env_name ($py)"
  fi
done

echo "[4/6] Checkpoints & Assets Check"
check_path() {
  local label="$1" path="$2"
  if [ -e "$path" ]; then
    sz=$(du -sh "$path" 2>/dev/null | cut -f1)
    echo "  [OK] $label ($sz): $path"
  else
    echo "  [MISSING] $label: $path"
  fi
}
check_path "AgenticRoboRL rl-v006" "/root/rivermind-data/models/AgenticRoboRL-Qwen3.5-9B/rl-v006/model.safetensors"
check_path "AgenticRoboRL sft"     "/root/rivermind-data/models/AgenticRoboRL-Qwen3.5-9B/sft/model.safetensors"
check_path "Pi0.5 LIBERO-130 SFT"  "/root/rivermind-data/models/RLinf-Pi05-LIBERO-130-fullshot-SFT/model.safetensors"
check_path "Robometer-4B-LIBERO"   "/root/rivermind-data/models/robometer-4b-fft-libero"
check_path "SAM3 checkpoint"       "/root/rivermind-data/models/sam3/sam3.pt"
check_path "RPent-memory dataset"  "/root/rivermind-data/datasets/RPent-memory"
check_path "RPent@f70d720 repo"    "/root/rivermind-data/workspace/RPent-f70d720"
check_path "AgenticRoboRL repo"    "/root/rivermind-data/workspace/AgenticRoboRL"

echo "[5/6] RPent Post-Install Patches Check (SAM3 BPE & liberopro NullMount)"
if [ -x /root/rivermind-data/envs/rpent/bin/python ]; then
  /root/rivermind-data/envs/rpent/bin/python - << 'EOF'
import os, pathlib
try:
    import sam3
    bpe = pathlib.Path(sam3.__file__).resolve().parents[1] / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    print(f"  [{'OK' if bpe.exists() else 'MISSING'}] SAM3 BPE vocab: {bpe}")
except Exception as e:
    print(f"  [ERR] sam3 import: {e}")
try:
    import mujoco
    print(f"  [{'OK' if mujoco.__version__ == '3.3.0' else 'WARN'}] mujoco=={mujoco.__version__} (expected 3.3.0)")
except Exception as e:
    print(f"  [ERR] mujoco import: {e}")
try:
    import glob, liberopro.liberopro.envs.robots as pkg
    bad = []
    for f in glob.glob(os.path.join(os.path.dirname(pkg.__file__), "*.py")):
        if "return None" in open(f).read() and "def default_base" in open(f).read():
            bad.append(os.path.basename(f))
    print(f"  [{'OK' if not bad else 'NEEDS_PATCH'}] liberopro NullMount check (unpatched={bad})")
except Exception as e:
    print(f"  [ERR] liberopro import: {e}")
EOF
fi

echo "[6/6] GPU EGL & Port Check"
if [ "$GPU_COUNT" -ge 1 ]; then
  /root/rivermind-data/envs/rpent/bin/python - << 'EOF'
import os
os.environ["MUJOCO_GL"] = "egl"
import mujoco
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body><geom type='box' size='0.1 0.1 0.1'/></body></worldbody></mujoco>")
d = mujoco.MjData(m)
r = mujoco.Renderer(m, height=64, width=64)
r.update_scene(d)
img = r.render()
print(f"  [OK] Headless MuJoCo EGL render shape={img.shape}")
EOF
  for port in 18100 18200 18300 18400 18500; do
    if ss -ltn 2>/dev/null | grep -q ":$port "; then
      echo "  [WARN] Port $port already in use"
    else
      echo "  [OK] Port $port free"
    fi
  done
fi
echo "Preflight check finished."
