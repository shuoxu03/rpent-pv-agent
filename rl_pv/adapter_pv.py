"""Process-Verified AgenticRoboRL adapter (`rpent_libero_pv`).

Extends `AgenticRoboRL/rl/adapters/rpent_libero.py` to compute composite shaped rewards:
    R = R_terminal + alpha * clip(max_progress, 0, 1) + beta * I(recovered) - gamma * excess_turns
with strict safety bounds so dense progress shaping (<= 0.35) can NEVER override
terminal task completion (1.0) and prevent reward hacking on LIBERO-PRO Goal suites.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

AGENTIC_RL_DIR = os.environ.get(
    "AGENTIC_ROBORL_DIR", "/root/rivermind-data/workspace/AgenticRoboRL"
)
if str(Path(AGENTIC_RL_DIR) / "rl") not in sys.path:
    sys.path.insert(0, str(Path(AGENTIC_RL_DIR) / "rl"))

from adapters import rpent_libero as _base  # noqa: E402

NAME = "rpent_libero_pv"

EPISODE_KEYS = _base.EPISODE_KEYS + (
    "reward_terminal",
    "max_progress",
    "recovered_after_failure",
    "early_stop_count",
    "escalated_human",
)
OUTCOME_METRICS = _base.OUTCOME_METRICS + ("max_progress", "early_stop_count")


def compute_shaped_reward(
    *,
    solved: bool,
    max_progress: float,
    recovered_after_failure: bool,
    turns_used: int | None,
    alpha: float = 0.25,
    beta: float = 0.10,
    gamma: float = 0.005,
    turn_baseline: int = 12,
    shaping_cap: float = 0.35,
) -> float:
    """Bounded process-verified reward preventing reward hacking while breaking sparse Goal plateaus."""
    r_term = 1.0 if solved else 0.0
    dense_prog = alpha * max(0.0, min(1.0, float(max_progress)))
    rec_bonus = beta if (solved and recovered_after_failure) else 0.0
    shaping = min(shaping_cap, dense_prog + rec_bonus)
    excess = max(0, int(turns_used or 0) - turn_baseline)
    turn_pen = min(0.15, gamma * excess)
    return round(float(r_term + shaping - turn_pen), 5)


def find_episodes(root: Path):
    alpha = float(os.environ.get("PV_REWARD_ALPHA", "0.25"))
    beta = float(os.environ.get("PV_REWARD_BETA", "0.10"))
    gamma = float(os.environ.get("PV_REWARD_GAMMA", "0.005"))

    for ep_dir, v in _base.find_episodes(root):
        pv_path = ep_dir / "pv_summary.json"
        pv: dict[str, Any] = {}
        if pv_path.exists():
            try:
                pv = json.loads(pv_path.read_text(encoding="utf-8"))
            except Exception:
                pv = {}

        max_progress = float(pv.get("max_progress", 1.0 if v.get("solved") else 0.0))
        recovered = bool(pv.get("recovered_after_failure", False))
        v["max_progress"] = max_progress
        v["recovered_after_failure"] = recovered
        v["early_stop_count"] = int(pv.get("early_stop_count", 0))
        v["escalated_human"] = bool(pv.get("escalated_human", False))
        v["reward_terminal"] = (1.0 if v["solved"] else 0.0) if v["valid"] else None

        if v["valid"]:
            v["reward"] = compute_shaped_reward(
                solved=bool(v["solved"]),
                max_progress=max_progress,
                recovered_after_failure=recovered,
                turns_used=v.get("turns_used"),
                alpha=alpha,
                beta=beta,
                gamma=gamma,
            )
        else:
            v["reward"] = None
        yield ep_dir, v


group_key = _base.group_key
group_name = _base.group_name
outcome_kind = _base.outcome_kind
post_success_turns = _base.post_success_turns
episode_extras = _base.episode_extras
