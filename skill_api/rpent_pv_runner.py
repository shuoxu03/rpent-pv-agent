#!/usr/bin/env python3
"""Drop-in CLI wrapper for `python -m rpent.cli.main` that installs PV hooks & writes `pv_summary.json`."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skill_api.rpent_pv_hook import install_rpent_pv_hooks, write_pv_episode_summary  # noqa: E402


def _extract_arg(argv: list[str], flag: str, default: str = "") -> str:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
    return default


def main() -> int:
    output_dir_str = _extract_arg(sys.argv[1:], "--output-dir", "")
    suite = _extract_arg(sys.argv[1:], "--suite", "")
    task = _extract_arg(sys.argv[1:], "--task", "0")
    if suite:
        os.environ["RPENT_CURRENT_SUITE"] = suite
    os.environ["RPENT_CURRENT_TASK"] = task

    runtime_state = None
    if os.environ.get("RPENT_PV_ENABLE", "1") == "1":
        runtime_state = install_rpent_pv_hooks(
            verifier_url=os.environ.get("RPENT_VERIFIER_URL") or None,
            early_stop=os.environ.get("RPENT_EARLY_STOP", "1") == "1",
            stall_delta=float(os.environ.get("RPENT_STALL_DELTA", "0.02")),
            stall_patience=int(os.environ.get("RPENT_STALL_PATIENCE", "2")),
            max_retries_before_escalate=int(os.environ.get("RPENT_MAX_RETRIES_BEFORE_ESCALATE", "2")),
            disable_replan=os.environ.get("RPENT_DISABLE_REPLAN", "0") == "1",
            skill_policy=os.environ.get("RPENT_SKILL_POLICY", "pi05"),
            alt_vla_url=os.environ.get("RPENT_ALT_VLA_URL", ""),
            memory_mode=os.environ.get("RPENT_MEMORY_MODE", "compact"),
            memory_root=os.environ.get("RPENT_MEMORY_ROOT", ""),
        )

    from rpent.cli.main import main as rpent_main

    rc = 0
    try:
        ret = rpent_main()
        rc = int(ret) if isinstance(ret, int) else 0
    finally:
        if runtime_state is not None and output_dir_str:
            ep_dir = Path(output_dir_str)
            solved = False
            for tr in sorted(ep_dir.glob("transcript_*.json")):
                try:
                    solved = bool(json.loads(tr.read_text(encoding="utf-8")).get("solved", False))
                    break
                except Exception:
                    pass
            write_pv_episode_summary(ep_dir, runtime_state, solved=solved)
    return rc


if __name__ == "__main__":
    sys.exit(main())
