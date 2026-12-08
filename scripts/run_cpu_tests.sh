#!/usr/bin/env bash
# Run full CPU-only unit & minimal-harness integration tests (0 GPU required).
set -euo pipefail
source /root/rivermind-data/env_vars.sh

PV_DIR=/root/rivermind-data/workspace/rpent-pv-agent
RL_DIR=/root/rivermind-data/workspace/AgenticRoboRL

echo "[1/3] Generating paired 200-episode LIBERO-PRO manifest..."
python3 "$PV_DIR/configs/build_manifest_200.py"

echo "[2/3] Running custom rpent-pv-agent pytest suite..."
PYTHONPATH="$PV_DIR:$RL_DIR/rl" python3 -m pytest -v "$PV_DIR/tests/test_pv_pipeline.py"

echo "[3/3] Running AgenticRoboRL upstream no-GPU unit tests + minimal 2-round loop..."
cd "$RL_DIR"
python3 -m pytest -q tests
rm -rf /root/rivermind-data/tmp/minimal_run_test
python3 rl/local_ctl.py train --config harnesses/minimal/harness.yaml \
  --run-dir /root/rivermind-data/tmp/minimal_run_test --weights w0 --rounds 2 --groups 4
echo "=== ALL CPU TESTS & MINIMAL LOOP PASSED ==="
