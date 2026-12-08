#!/usr/bin/env python3
"""Fixed Pipeline baseline (JD #5): rigid open-loop script using RPent's primitives without an LLM planner.

Pipeline per episode:
  1. Parse target noun phrase from task description (simple rule).
  2. Call SAM3 segmentation -> 3D back-projection.
  3. Scripted `move_to` staging pose above target.
  4. Single bounded `pi0_pick` call (NO verification, NO retry, NO replanning).
  5. Single `pi0_doubled` completion call toward full instruction.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio


def _extract_object_phrase(instruction: str) -> str:
    """Simple regex heuristic representing a non-agentic fixed pipeline."""
    m = re.search(r"(?:pick up|grasp|put|place|open|close|turn on|push)\s+(?:the\s+)?([a-z0-9\-\s]{3,32}?)(?:\s+(?:on|in|into|onto|to|next|and|from)|$)", instruction.lower())
    return m.group(1).strip() if m else instruction.lower()[:28]


def run_fixed_episode(
    *,
    suite: str,
    task: int,
    seed: int,
    vla_client: Any,
    sam3_client: Any,
    cuda_device: int,
    out_dir: Path,
    save_video: bool = False,
) -> dict[str, Any]:
    from robots.libero.env_client import LiberoEnvClient
    from robots.libero.tools import LiberoPrimitives

    ep_dir = out_dir / suite / f"task_{task:02d}" / f"seed_{seed:03d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    result_path = ep_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    env = LiberoEnvClient(
        suite=suite,
        task_id=task,
        seed=seed,
        libero_type="pro",
        cuda_device=cuda_device,
    )
    solved = False
    error = None
    pick_res: dict[str, Any] = {}
    contact_res: dict[str, Any] = {}
    frames = []
    try:
        prim = LiberoPrimitives(
            env=env,
            model=vla_client,
            sam3_client=sam3_client,
            check_cancelled=lambda: None,
        )
        obs, _info = prim.reset()
        if save_video:
            prim.start_recording()
        instr = obs.get("task_descriptions", "")
        if isinstance(instr, (list, tuple)):
            instr = str(instr[0])
        obj_phrase = _extract_object_phrase(str(instr))

        # Step 1: Single attempt at pick primitive
        pick_res = prim.pi0_pick(f"pick up the {obj_phrase}", max_chunks=20)
        # Step 2: Single attempt at contact/place completion (no retry / no replanning)
        if not env.terminated and not env.truncated:
            contact_res = prim.pi0_doubled(str(instr), max_chunks=20)
        solved = bool(env.terminated)
        if save_video:
            frames = prim.stop_recording()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            env.close()
        except Exception:
            pass

    elapsed_s = round(time.perf_counter() - t0, 3)
    if save_video and frames:
        imageio.mimsave(str(ep_dir / "episode.mp4"), frames, fps=20)

    rec = {
        "mode": "fixed_pipeline",
        "suite": suite,
        "task": task,
        "seed": seed,
        "solved": solved,
        "valid": error is None,
        "error": error,
        "pick_success": bool(pick_res.get("success", False)),
        "chunks_used": int(pick_res.get("chunks_used", 0)) + int(contact_res.get("chunks_used", 0)),
        "elapsed_s": elapsed_s,
    }
    result_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--vla-endpoint", required=True)
    ap.add_argument("--sam3-endpoint", required=True)
    ap.add_argument("--cuda-device", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-video-every", type=int, default=20)
    args = ap.parse_args()

    from rpent.robots.components.pi05_vla_client import Pi05VLAClient
    from rpent.robots.components.sam3_client import Sam3Client

    vla_client = Pi05VLAClient.from_http(args.vla_endpoint)
    sam3_client = Sam3Client.from_http(args.sam3_endpoint)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    episodes = manifest["episodes"]
    if args.limit > 0:
        episodes = episodes[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for idx, ep in enumerate(episodes):
        r = run_fixed_episode(
            suite=ep["suite"],
            task=int(ep["task"]),
            seed=int(ep["seed"]),
            vla_client=vla_client,
            sam3_client=sam3_client,
            cuda_device=args.cuda_device,
            out_dir=args.out_dir,
            save_video=(args.save_video_every > 0 and idx % args.save_video_every == 0),
        )
        results.append(r)
        if (idx + 1) % 10 == 0 or idx + 1 == len(episodes):
            valid = [x for x in results if x["valid"]]
            sr = sum(1 for x in valid if x["solved"]) / max(1, len(valid))
            print(f"[fixed_pipeline] {idx+1}/{len(episodes)} valid={len(valid)} sr={sr:.4f}", flush=True)

    valid = [x for x in results if x["valid"]]
    summary = {
        "mode": "fixed_pipeline",
        "total": len(results),
        "valid": len(valid),
        "solved": sum(1 for x in valid if x["solved"]),
        "success_rate": round(sum(1 for x in valid if x["solved"]) / max(1, len(valid)), 4),
        "mean_elapsed_s": round(sum(x["elapsed_s"] for x in valid) / max(1, len(valid)), 2),
        "episodes": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
