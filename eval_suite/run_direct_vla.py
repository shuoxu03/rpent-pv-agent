#!/usr/bin/env python3
"""Direct Execution baseline: run frozen Pi0.5 (or alternate SkillAPI policy) end-to-end on LIBERO-PRO.

Evaluates the exact same `(suite, task, seed)` manifest as the Agent Harness (JD #5)
without any high-level planner, memory, or visual grounding wrapper.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skill_api.policy_router import HttpGenericPolicyClient  # noqa: E402


def run_single_episode(
    *,
    suite: str,
    task: int,
    seed: int,
    vla_client: Any,
    cuda_device: int,
    max_chunks: int,
    out_dir: Path,
    save_video: bool = False,
) -> dict[str, Any]:
    from robots.libero.env_client import LiberoEnvClient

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
    frames: list[np.ndarray] = []
    chunks_used = 0
    solved = False
    error = None
    try:
        obs, _info = env.reset()
        for c in range(max_chunks):
            obs.setdefault("extra_view_images", None)
            actions, _ = vla_client.predict_action_batch(obs, mode="eval")
            chunks_used = c + 1
            chunk_obs, _r, terminated, truncated, _i = env.chunk_step(
                actions, return_all_frames=save_video
            )
            if save_video and isinstance(chunk_obs, list):
                for co in chunk_obs:
                    frames.append(np.ascontiguousarray(np.asarray(co["main_images"])))
                obs = chunk_obs[-1]
            else:
                obs = chunk_obs[-1] if isinstance(chunk_obs, list) else chunk_obs
            if terminated or truncated or env.terminated or env.truncated:
                solved = bool(terminated or env.terminated)
                break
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
        "mode": "direct_vla",
        "suite": suite,
        "task": task,
        "seed": seed,
        "solved": solved,
        "valid": error is None,
        "error": error,
        "chunks_used": chunks_used,
        "elapsed_s": elapsed_s,
    }
    result_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--vla-endpoint", required=True)
    ap.add_argument("--policy-type", choices=("pi05", "generic_http"), default="pi05")
    ap.add_argument("--cuda-device", type=int, default=1)
    ap.add_argument("--max-chunks", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-video-every", type=int, default=20)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    episodes = manifest["episodes"]
    if args.limit > 0:
        episodes = episodes[: args.limit]

    if args.policy_type == "pi05":
        from rpent.robots.components.pi05_vla_client import Pi05VLAClient
        vla_client = Pi05VLAClient.from_http(args.vla_endpoint)
    else:
        vla_client = HttpGenericPolicyClient(args.vla_endpoint, policy_name="dp_act")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for idx, ep in enumerate(episodes):
        r = run_single_episode(
            suite=ep["suite"],
            task=int(ep["task"]),
            seed=int(ep["seed"]),
            vla_client=vla_client,
            cuda_device=args.cuda_device,
            max_chunks=args.max_chunks,
            out_dir=args.out_dir,
            save_video=(args.save_video_every > 0 and idx % args.save_video_every == 0),
        )
        results.append(r)
        if (idx + 1) % 10 == 0 or idx + 1 == len(episodes):
            valid = [x for x in results if x["valid"]]
            sr = sum(1 for x in valid if x["solved"]) / max(1, len(valid))
            print(f"[direct_vla] {idx+1}/{len(episodes)} valid={len(valid)} sr={sr:.4f}", flush=True)

    valid = [x for x in results if x["valid"]]
    summary = {
        "mode": "direct_vla",
        "policy_type": args.policy_type,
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
