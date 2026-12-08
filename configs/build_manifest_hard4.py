#!/usr/bin/env python3
"""Build paired LIBERO-PRO evaluation manifests focused on the 4 high-headroom hard suites.

Target suites (40 tasks total; excludes saturated spatial_* and object_* where rl-v006 is 86-96%):
  - libero_goal_task (10 tasks)
  - libero_goal_swap (10 tasks)
  - libero_10_task   (Long-Task, 10 tasks)
  - libero_10_swap   (Long-Swap, 10 tasks)

Strict seed separation (zero train/val/test leakage):
  - eval_init_ids: [1..K] (paired across Condition A/B/C; K in {3, 4, 5} -> 120, 160, or 200 eps)
  - val_init_ids:  [45..49] (used ONLY for Robometer tau* calibration and Offline LoRA RFT collection)
  - train_init_ids:[11..44] (unused unless extended online RL is run later)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HARD4_SUITES = [
    "libero_goal_task",
    "libero_goal_swap",
    "libero_10_task",
    "libero_10_swap",
]

# Upstream LIBERO-PRO-assets ships 0 initial states for libero_10_task/task_02
# (causing ZeroDivisionError in env_server.py:123). Replace task 2 with task 1
# when sampling 5 tasks/suite so all 4 suites have 5/5 valid tasks.
SUITE_FIVE_TASK_IDS = {
    "libero_goal_task": [0, 2, 4, 6, 8],
    "libero_goal_swap": [0, 2, 4, 6, 8],
    "libero_10_task":   [0, 1, 4, 6, 8],
    "libero_10_swap":   [0, 2, 4, 6, 8],
}

SUITE_FOUR_TASK_IDS = {
    "libero_goal_task": [0, 2, 4, 6],
    "libero_goal_swap": [0, 2, 4, 6],
    "libero_10_task":   [0, 1, 4, 6],
    "libero_10_swap":   [0, 2, 4, 6],
}


def build_hard4_manifest(
    out_dir: Path,
    eval_seeds: int = 3,
    val_seeds: int = 2,
    tasks_per_suite: int = 5,
    train_seeds: int = 34,
    eval_seed_start: int = 1,
    val_seed_start: int = 45,
    train_seed_start: int = 11,
    prefix: str = "eval",
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_ids = list(range(eval_seed_start, eval_seed_start + eval_seeds))
    val_ids = list(range(val_seed_start, val_seed_start + val_seeds))
    train_ids = list(range(train_seed_start, train_seed_start + train_seeds))
    assert set(eval_ids).isdisjoint(val_ids) and set(eval_ids).isdisjoint(train_ids) and set(val_ids).isdisjoint(train_ids)

    tasks = []
    episodes = []
    suite_task_map: dict[str, list[int]] = {}
    for suite in HARD4_SUITES:
        if tasks_per_suite == 5:
            task_ids = SUITE_FIVE_TASK_IDS[suite]
        elif tasks_per_suite == 4:
            task_ids = SUITE_FOUR_TASK_IDS[suite]
        else:
            task_ids = [t for t in range(tasks_per_suite) if not (suite == "libero_10_task" and t == 2)]
        suite_task_map[suite] = task_ids
        for task in task_ids:
            tid = f"{suite}_t{task:02d}"
            tasks.append({
                "task_id": tid,
                "suite": suite,
                "task": task,
                "init_ids": train_ids,
                "eval_init_ids": eval_ids,
                "val_init_ids": val_ids,
            })
            for seed in eval_ids:
                episodes.append({"task_id": tid, "suite": suite, "task": task, "seed": seed})

    n_eps = len(episodes)
    jsonl_path = out_dir / f"{prefix}_tasks_hard4.jsonl"
    manifest_path = out_dir / f"{prefix}_manifest_hard4.json"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in tasks:
            f.write(json.dumps(row) + "\n")
    manifest = {
        "name": f"libero_pro_hard4_paired_{n_eps}",
        "suites": HARD4_SUITES,
        "tasks_per_suite": tasks_per_suite,
        "suite_task_indices": suite_task_map,
        "eval_seeds": eval_ids,
        "val_seeds": val_ids,
        "total_tasks": len(tasks),
        "total_eval_episodes": n_eps,
        "total_val_episodes": len(tasks) * len(val_ids),
        "episodes": episodes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return jsonl_path, manifest_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--tasks-per-suite", type=int, default=5, help="5->[0,2,4,6,8] (20 tasks), 10->all 39 valid tasks")
    ap.add_argument("--eval-seeds", type=int, default=3, help="number of eval seeds")
    ap.add_argument("--eval-seed-start", type=int, default=1, help="first eval seed (use 3 for V3 zero-overlap with V2)")
    ap.add_argument("--val-seeds", type=int, default=2, help="disjoint val seeds starting at 45")
    ap.add_argument("--train-seeds", type=int, default=34, help="disjoint train seeds starting at 11")
    ap.add_argument("--prefix", default="eval", help="filename prefix (eval -> eval_tasks_hard4.jsonl)")
    args = ap.parse_args()
    j, m = build_hard4_manifest(
        args.out_dir,
        args.eval_seeds,
        args.val_seeds,
        args.tasks_per_suite,
        args.train_seeds,
        eval_seed_start=args.eval_seed_start,
        prefix=args.prefix,
    )
    mf = json.loads(m.read_text(encoding="utf-8"))
    print(f"Wrote {j} and {m} (tasks={mf['total_tasks']}, eval={mf['total_eval_episodes']} eps {mf['eval_seeds']}, val={mf['total_val_episodes']} eps {mf['val_seeds']}, train={mf['total_tasks']*args.train_seeds} eps)")


if __name__ == "__main__":
    main()
