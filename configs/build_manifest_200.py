#!/usr/bin/env python3
"""Generate paired 200-episode LIBERO-PRO manifest covering all 8 suites x 5 tasks x 5 seeds."""
from __future__ import annotations

import json
from pathlib import Path

SUITES = [
    "libero_spatial_task",
    "libero_spatial_swap",
    "libero_object_task",
    "libero_object_swap",
    "libero_goal_task",
    "libero_goal_swap",
    "libero_10_task",
    "libero_10_swap",
]
SELECTED_TASKS = [0, 2, 4, 6, 8]
EVAL_SEEDS = [1, 2, 3, 4, 5]
VAL_SEEDS = [45, 46, 47, 48, 49]
TRAIN_SEEDS = list(range(11, 45))


def generate(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_jsonl = out_dir / "eval_tasks_200.jsonl"
    manifest_json = out_dir / "eval_manifest_200.json"

    episodes = []
    with tasks_jsonl.open("w", encoding="utf-8") as f:
        for suite in SUITES:
            for tid in SELECTED_TASKS:
                row = {
                    "task_id": f"{suite}/{tid}",
                    "suite": suite,
                    "task": tid,
                    "init_ids": TRAIN_SEEDS,
                    "eval_init_ids": EVAL_SEEDS,
                    "val_init_ids": VAL_SEEDS,
                }
                f.write(json.dumps(row) + "\n")
                for seed in EVAL_SEEDS:
                    episodes.append({"suite": suite, "task": tid, "seed": seed})

    manifest = {
        "name": "libero_pro_paired_200",
        "description": "Balanced 8-suite LIBERO-PRO paired evaluation manifest (8 suites x 5 tasks x 5 eval seeds = 200 episodes)",
        "suites": SUITES,
        "selected_tasks": SELECTED_TASKS,
        "eval_seeds": EVAL_SEEDS,
        "total_episodes": len(episodes),
        "episodes": episodes,
    }
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {tasks_jsonl} ({len(SUITES)*len(SELECTED_TASKS)} tasks) and {manifest_json} ({len(episodes)} episodes).")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent)
