#!/usr/bin/env python3
"""Offline KL-Anchored Multimodal LoRA Policy Optimization (KL-RFT & Dual-Clip PPO) on 2xL40S.

Upgrades over V2 naive SFT:
  1. Zero-VRAM Reference Policy Anchor: uses exact proxy-recorded `output_logprobs` from `rl-v006`
     stored in every `rl_turns/turn_*.json.gz` to compute exact Schulman k3 KL(pi_theta || pi_ref)
     with ZERO extra GPU memory for a frozen reference copy!
  2. Two selectable offline policy optimization modes:
     - `kl_rft`: KL-regularized rejection-sampled fine-tuning on solved trajectories, upweighting
       failure-recovered trajectories (1.5x) and clean low-turn solves while strictly anchoring
       to `rl-v006` via `kl_beta * KL_k3` to prevent policy drift/overfitting.
     - `offline_ppo`: Process-Verified Offline Dual-Clip PPO + Leave-One-Out task advantage
       (matching AgenticRoboRL arXiv:2610.28589) + Robometer turn credit assignment + KL_k3.
  3. Strict Gate-A prompt-token identity (`p_ids == prompt_token_ids`), assistant-only chunked
     log-prob (`--ce-chunk 512`), frozen `visual.*` ViT (DDP-safe on text-only Turn 0),
     and built-in held-out validation loss/KL telemetry.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any

# Disable HF Hub kernel auto-downloads (offline-safe native PyTorch/SDPA kernels on L40S)
os.environ.setdefault("USE_HUB_KERNELS", "0")


def _detect_first_solved_turn(tr: dict[str, Any]) -> int | None:
    stats = tr.get("stats") or {}
    if isinstance(stats.get("first_solved_turn"), int):
        return int(stats["first_solved_turn"])
    # Fallback: scan messages for first tool message containing terminated: true
    msgs = tr.get("messages") or []
    asst_idx = -1
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            asst_idx += 1
        elif role == "tool":
            c = str(m.get("content") or "")
            if '"terminated": true' in c or '"terminated":true' in c:
                return max(0, asst_idx)
    return None


def build_rft_dataset(
    rollout_roots: list[Path],
    out_jsonl: Path,
    max_turns_per_episode: int = 16,
    max_total_tokens: int = 44000,
    max_output_tokens: int = 12000,
    recovery_weight: float = 1.5,
    mode: str = "kl_rft",
    val_frac: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract Gate-A-ready multi-turn proxy samples (`rl_turns/turn_*.json.gz`).

    - `mode == "kl_rft"`: keeps solved episodes (pre-success turns only), upweighting recovered
      and efficient solves (`advantage = +1.0`).
    - `mode == "offline_ppo"`: keeps BOTH solved and failed episodes for tasks with mixed outcomes,
      computes per-task leave-one-out advantage, and concentrates negative advantage on late/stalled
      turns of failed episodes (protecting early read_text_file / initial grounding turns).
    """
    rng = random.Random(seed)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    episodes_meta: list[dict[str, Any]] = []
    n_eps_seen = 0
    n_eps_solved = 0
    n_eps_recovered = 0
    n_turns_skipped_len = 0

    for root in rollout_roots:
        if not root.exists():
            continue
        for tr_path in sorted(root.rglob("transcript_*.json")):
            if ".stale_" in tr_path.as_posix():
                continue
            ep_dir = tr_path.parent
            try:
                tr = json.loads(tr_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "solved" not in tr:
                continue
            n_eps_seen += 1
            solved = bool(tr.get("solved"))
            if solved:
                n_eps_solved += 1
            if mode == "kl_rft" and not solved:
                continue

            pv: dict[str, Any] = {}
            if (ep_dir / "pv_summary.json").exists():
                try:
                    pv = json.loads((ep_dir / "pv_summary.json").read_text(encoding="utf-8"))
                except Exception:
                    pass
            recovered = bool(pv.get("recovered_after_failure", False))
            if solved and recovered:
                n_eps_recovered += 1

            turns_dir = ep_dir / "rl_turns"
            if not turns_dir.is_dir():
                continue
            turn_files = sorted(turns_dir.glob("turn_*.json.gz"))
            if not turn_files:
                continue

            first_solved_turn = _detect_first_solved_turn(tr) if solved else None
            valid_turns: list[tuple[str, int, int, int, bool]] = []
            for idx_t, tf in enumerate(turn_files):
                if first_solved_turn is not None and idx_t > first_solved_turn:
                    break
                try:
                    rec = json.loads(gzip.decompress(tf.read_bytes()))
                except Exception:
                    continue
                p_ids = rec.get("prompt_token_ids") or []
                o_ids = rec.get("output_token_ids") or []
                o_lps = rec.get("output_logprobs") or []
                if not p_ids or not o_ids:
                    continue
                if len(o_ids) > max_output_tokens or (len(p_ids) + len(o_ids)) > max_total_tokens:
                    n_turns_skipped_len += 1
                    continue
                has_ref = isinstance(o_lps, list) and len(o_lps) == len(o_ids)
                valid_turns.append((tf.name, idx_t, len(p_ids), len(o_ids), has_ref))

            if not valid_turns:
                continue
            suite = str(tr.get("suite") or ep_dir.parents[2].name)
            task = int(tr.get("task", 0))
            episodes_meta.append({
                "episode_dir": str(ep_dir),
                "task_key": f"{suite}_t{task:02d}",
                "suite": suite,
                "task": task,
                "solved": solved,
                "recovered": recovered,
                "elapsed_s": float(tr.get("elapsed_s") or 0.0),
                "max_progress": float(pv.get("max_progress", 1.0 if solved else 0.0)),
                "early_stopped": bool(pv.get("episode_early_stopped", False) or int(pv.get("early_stop_count", 0)) > 0),
                "valid_turns": valid_turns,
            })

    # Compute efficiency baseline (median turns among solved episodes)
    solved_turn_lens = [len(e["valid_turns"]) for e in episodes_meta if e["solved"]]
    med_solved_turns = float(statistics.median(solved_turn_lens)) if solved_turn_lens else 16.0

    # Per-task leave-one-out advantages for offline_ppo
    ep_advantages: dict[str, float] = {}
    if mode == "offline_ppo":
        by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for e in episodes_meta:
            by_task[e["task_key"]].append(e)
        for tkey, grp in by_task.items():
            # Reward: solved gets 1.0 (+0.15 recovery bonus); failed gets 0.0 (anti-hacking separation)
            rewards = [
                (1.0 + (0.15 if e["recovered"] else 0.0)) if e["solved"] else 0.0
                for e in grp
            ]
            if len(grp) >= 2 and (max(rewards) - min(rewards)) > 1e-6:
                tot_r = sum(rewards)
                for e, r_i in zip(grp, rewards):
                    loo_mean = (tot_r - r_i) / (len(grp) - 1)
                    ep_advantages[e["episode_dir"]] = float(max(-1.0, min(1.5, r_i - loo_mean)))
            else:
                # Single-outcome task: keep solved with mild positive advantage, skip all-failed tasks
                for e in grp:
                    if e["solved"]:
                        ep_advantages[e["episode_dir"]] = 0.5
                    else:
                        ep_advantages[e["episode_dir"]] = 0.0
    else:
        for e in episodes_meta:
            ep_advantages[e["episode_dir"]] = 1.0

    rows: list[dict[str, Any]] = []
    n_neg_turns = 0
    for e in episodes_meta:
        adv = ep_advantages.get(e["episode_dir"], 0.0)
        if abs(adv) < 1e-6:
            continue
        valid_turns = e["valid_turns"]
        if adv < 0:
            # Process-verified credit assignment for failed episodes:
            # Skip first 3 turns (guide reading & initial scene inspection) and take up to
            # `max_turns_per_episode // 2` late/stalled turns so we penalize stalling loops,
            # NOT healthy initial grounding!
            late_turns = valid_turns[min(3, max(0, len(valid_turns) - 2)):]
            cap_neg = max(2, max_turns_per_episode // 2)
            selected = late_turns[-cap_neg:] if len(late_turns) > cap_neg else late_turns
        elif len(valid_turns) > max_turns_per_episode:
            must = [valid_turns[0]] + valid_turns[-2:]
            mid = valid_turns[1:-2]
            keep_mid = rng.sample(mid, max(0, max_turns_per_episode - len(must)))
            selected = sorted(set(must + keep_mid), key=lambda x: x[1])
        else:
            selected = valid_turns

        if not selected:
            continue
        # Weighting: recovery bonus + mild efficiency preference on solved episodes
        eff_mult = 1.0
        if e["solved"]:
            rel_eff = (med_solved_turns - len(valid_turns)) / max(1.0, med_solved_turns)
            eff_mult = 1.0 + 0.25 * max(-0.25, min(0.4, rel_eff))
        ep_weight = float((recovery_weight if (e["solved"] and e["recovered"]) else 1.0) * eff_mult)
        # Keep negative episodes gently weighted (0.5x) so PPO never over-penalizes exploration
        if adv < 0:
            ep_weight *= 0.5
        turn_w = round(ep_weight / len(selected), 6)

        for fname, idx_t, n_p, n_o, has_ref in selected:
            if adv < 0:
                n_neg_turns += 1
            rows.append({
                "episode_dir": e["episode_dir"],
                "task_key": e["task_key"],
                "suite": e["suite"],
                "turn_file": fname,
                "turn_idx": idx_t,
                "n_prompt": n_p,
                "n_output": n_o,
                "has_ref_logprobs": has_ref,
                "solved": e["solved"],
                "recovered": e["recovered"],
                "advantage": round(float(adv), 6),
                "weight": turn_w,
            })

    # Episode-grouped train/val split so no episode leaks across train & val loss monitoring
    ep_dirs_unique = sorted({r["episode_dir"] for r in rows})
    rng.shuffle(ep_dirs_unique)
    val_ep_set: set[str] = set()
    if val_frac > 0.0 and len(ep_dirs_unique) >= 5:
        n_val_eps = max(1, int(round(len(ep_dirs_unique) * val_frac)))
        val_ep_set = set(ep_dirs_unique[:n_val_eps])

    train_rows = [r for r in rows if r["episode_dir"] not in val_ep_set]
    val_rows = [r for r in rows if r["episode_dir"] in val_ep_set]
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    val_path = out_jsonl.with_suffix(".val.jsonl")
    if val_rows:
        with val_path.open("w", encoding="utf-8") as f:
            for r in val_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "mode": mode,
        "episodes_seen": n_eps_seen,
        "episodes_solved": n_eps_solved,
        "episodes_recovered": n_eps_recovered,
        "total_turn_samples": len(train_rows),
        "val_turn_samples": len(val_rows),
        "val_jsonl": str(val_path) if val_rows else None,
        "pos_turn_samples": len(train_rows) - sum(1 for r in train_rows if r["advantage"] < 0),
        "neg_turn_samples": sum(1 for r in train_rows if r["advantage"] < 0),
        "turns_with_ref_logprobs": sum(1 for r in train_rows if r["has_ref_logprobs"]),
        "turns_skipped_length": n_turns_skipped_len,
    }


def _logp_chunked(lm_head, hidden, labels, chunk_size: int):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def _chunk_fn(h_c, w_c, y_c):
        logits = F.linear(h_c, w_c).float()
        return -F.cross_entropy(logits, y_c, reduction="none")

    T = labels.numel()
    if chunk_size <= 0 or T <= chunk_size:
        return _chunk_fn(hidden[0], lm_head.weight, labels)
    parts = []
    for start in range(0, T, chunk_size):
        hc = hidden[0, start : start + chunk_size]
        yc = labels[start : start + chunk_size]
        if torch.is_grad_enabled():
            parts.append(checkpoint(_chunk_fn, hc, lm_head.weight, yc, use_reentrant=False))
        else:
            parts.append(_chunk_fn(hc, lm_head.weight, yc))
    return torch.cat(parts, dim=0)


def compute_policy_loss(
    lp,
    ref_lp,
    *,
    mode: str,
    advantage: float,
    kl_beta: float,
    clip_eps: float = 0.2,
    dual_clip_c: float = 3.0,
    tis_cap: float = 2.0,
):
    """Pure-PyTorch KL-RFT or Dual-Clip PPO + TIS + Schulman k3 KL loss."""
    import torch

    nll = -lp.mean()
    kl_k3 = torch.zeros((), device=lp.device, dtype=torch.float32)
    clip_frac = 0.0

    if ref_lp is not None and ref_lp.numel() == lp.numel():
        # Schulman k3 unbiased non-negative KL estimator: exp(log(p_ref/p)) - log(p_ref/p) - 1
        log_ref_minus_pi = torch.clamp(ref_lp - lp, -6.0, 6.0)
        kl_k3 = (torch.exp(log_ref_minus_pi) - log_ref_minus_pi - 1.0).mean()

    if mode == "offline_ppo" and ref_lp is not None and ref_lp.numel() == lp.numel():
        log_is = torch.clamp(lp - ref_lp, -6.0, 6.0)
        ratio = torch.exp(log_is)
        # Dual-Clip PPO (matching AgenticRoboRL) with truncated importance weighting
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        adv_t = float(advantage)
        surr1 = ratio * adv_t
        surr2 = clipped * adv_t
        if adv_t >= 0.0:
            pg_tok = torch.minimum(surr1, surr2)
        else:
            pg_tok = torch.maximum(torch.minimum(surr1, surr2), torch.full_like(surr1, dual_clip_c * adv_t))
        # Mild TIS cap on extreme ratio tokens to keep offline gradients bounded
        tis_mask = (ratio.detach() <= tis_cap).float()
        pg_loss = -(pg_tok * tis_mask).sum() / torch.clamp(tis_mask.sum(), min=1.0)
        clip_frac = float(((ratio.detach() < (1.0 - clip_eps)) | (ratio.detach() > (1.0 + clip_eps))).float().mean().item())
        loss = pg_loss + kl_beta * kl_k3
    else:
        loss = nll + kl_beta * kl_k3

    return loss, nll, kl_k3, clip_frac


def train_rft_lora(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import AutoModelForImageTextToText, AutoProcessor

    agentic_rl_dir = Path(
        os.environ.get("AGENTIC_ROBORL_DIR", "/root/rivermind-data/workspace/AgenticRoboRL")
    )
    sys.path.insert(0, str(agentic_rl_dir / "sft"))
    from chat_dataset import prepare_messages  # noqa: E402

    use_dist = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if use_dist:
        dist.init_process_group("nccl", timeout=timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    else:
        rank, world, local_rank = 0, 1, 0

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    def log0(*msg):
        if rank == 0:
            print(*msg, flush=True)

    rows = [json.loads(l) for l in open(args.dataset, encoding="utf-8") if l.strip()]
    if args.max_train_tokens > 0:
        rows = [r for r in rows if (int(r.get("n_prompt", 0)) + int(r.get("n_output", 0))) <= args.max_train_tokens]
    if not rows:
        raise RuntimeError(f"Empty dataset after length filter: {args.dataset}")

    val_rows: list[dict[str, Any]] = []
    if args.val_dataset and Path(args.val_dataset).exists():
        val_rows = [json.loads(l) for l in open(args.val_dataset, encoding="utf-8") if l.strip()]
        if args.max_train_tokens > 0:
            val_rows = [r for r in val_rows if (int(r.get("n_prompt", 0)) + int(r.get("n_output", 0))) <= args.max_train_tokens]

    processor = AutoProcessor.from_pretrained(args.model_path)

    def encode_sample(r: dict[str, Any]) -> dict[str, Any] | None:
        ep = r["episode_dir"]
        rec = json.loads(gzip.decompress(Path(ep, "rl_turns", r["turn_file"]).read_bytes()))
        msgs, images = prepare_messages({"messages": rec["messages"]}, root=ep)
        tools = rec["request"].get("tools")
        prefix = processor.apply_chat_template(
            msgs, tools=tools, add_generation_prompt=True, tokenize=False
        )
        enc = processor(text=[prefix], images=images if images else None, return_tensors="pt")
        p_ids = enc["input_ids"][0]
        gate_a_ok = p_ids.tolist() == rec["prompt_token_ids"]
        o_ids = torch.tensor(rec["output_token_ids"], dtype=p_ids.dtype)
        if not gate_a_ok or o_ids.numel() == 0:
            return None
        o_lps = rec.get("output_logprobs")
        ref_lp = None
        if isinstance(o_lps, list) and len(o_lps) == o_ids.numel():
            ref_lp = torch.tensor(o_lps, dtype=torch.float32)
        out: dict[str, Any] = {
            "input_ids": torch.cat([p_ids, o_ids])[None],
            "attention_mask": torch.ones(1, p_ids.numel() + o_ids.numel(), dtype=torch.long),
            "n_prompt": int(p_ids.numel()),
            "weight": float(r.get("weight", 1.0)),
            "advantage": float(r.get("advantage", 1.0)),
            "ref_lp": ref_lp,
        }
        if images:
            out["pixel_values"] = enc["pixel_values"]
            out["image_grid_thw"] = enc["image_grid_thw"]
            if "mm_token_type_ids" in enc:
                mm = enc["mm_token_type_ids"][0]
                out["mm_token_type_ids"] = torch.cat([mm, torch.zeros_like(o_ids)])[None]
        return out

    base = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    candidate_targets = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkvz", "out_proj",
    ]
    lm_leaf_names = {
        n.split(".")[-1]
        for n, m in base.named_modules()
        if isinstance(m, torch.nn.Linear) and "visual" not in n
    }
    targets = [t for t in candidate_targets if t in lm_leaf_names] or ["q_proj", "v_proj"]
    target_regex = r"^(?!.*visual).*\.(?:" + "|".join(targets) + r")$"
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_regex,
        ),
    ).to(device)
    if rank == 0:
        peft_model.print_trainable_parameters()

    class LoRARFTWrapper(torch.nn.Module):
        def __init__(self, inner_peft: torch.nn.Module, ce_chunk: int):
            super().__init__()
            self.peft_model = inner_peft
            self.ce_chunk = ce_chunk

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            n_prompt: int,
            pixel_values: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            mm_token_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            kw: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "use_cache": False,
            }
            if pixel_values is not None:
                kw["pixel_values"] = pixel_values.to(torch.bfloat16)
            if image_grid_thw is not None:
                kw["image_grid_thw"] = image_grid_thw
            if mm_token_type_ids is not None:
                kw["mm_token_type_ids"] = mm_token_type_ids
            backbone = getattr(self.peft_model.base_model.model, "model", None)
            if backbone is not None:
                hidden = backbone(**kw).last_hidden_state
            else:
                hidden = self.peft_model(**kw, output_hidden_states=True).hidden_states[-1]
            h_out = hidden[:, n_prompt - 1 : -1, :]
            y_out = input_ids[0, n_prompt:]
            lm_head = self.peft_model.base_model.model.lm_head
            return _logp_chunked(lm_head, h_out, y_out, self.ce_chunk)

    wrapper = LoRARFTWrapper(peft_model, args.ce_chunk).to(device)
    model = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=False) if use_dist else wrapper
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)

    # Pre-validate Gate-A per rank and balance counts so DDP never deadlocks
    my_raw = list(range(rank, len(rows), world))
    local_valid_idxs: list[int] = []
    for idx in my_raw:
        if encode_sample(rows[idx]) is not None:
            local_valid_idxs.append(idx)
    log0(f"[lora-{args.mode}] Rank0 Gate-A pass: {len(local_valid_idxs)}/{len(my_raw)} samples (world={world}, kl_beta={args.kl_beta})")

    if use_dist:
        cnt_t = torch.tensor(len(local_valid_idxs), device=device, dtype=torch.long)
        dist.all_reduce(cnt_t, op=dist.ReduceOp.MIN)
        local_valid_idxs = local_valid_idxs[: int(cnt_t.item())]

    if not local_valid_idxs:
        raise RuntimeError("No Gate-A valid multimodal turn samples found!")

    # Prepare small held-out val set on rank 0 (max 32 turns for fast periodic eval)
    val_valid_rows: list[dict[str, Any]] = []
    if rank == 0 and val_rows:
        for vr in val_rows[:48]:
            if encode_sample(vr) is not None:
                val_valid_rows.append(vr)
            if len(val_valid_rows) >= 24:
                break
        log0(f"[lora-{args.mode}] Held-out val turns ready: {len(val_valid_rows)}")

    def run_val_eval() -> dict[str, float] | None:
        if rank != 0 or not val_valid_rows:
            return None
        wrapper.eval()
        nlls, kls = [], []
        with torch.no_grad():
            for vr in val_valid_rows:
                b = encode_sample(vr)
                if b is None:
                    continue
                lp = wrapper(
                    input_ids=b["input_ids"].to(device),
                    attention_mask=b["attention_mask"].to(device),
                    n_prompt=b["n_prompt"],
                    pixel_values=b["pixel_values"].to(device) if "pixel_values" in b else None,
                    image_grid_thw=b["image_grid_thw"].to(device) if "image_grid_thw" in b else None,
                    mm_token_type_ids=b["mm_token_type_ids"].to(device) if "mm_token_type_ids" in b else None,
                )
                ref_lp = b["ref_lp"].to(device) if b["ref_lp"] is not None else None
                _, nll, kl_k3, _ = compute_policy_loss(
                    lp, ref_lp, mode="kl_rft", advantage=1.0, kl_beta=args.kl_beta
                )
                nlls.append(float(nll.item()))
                kls.append(float(kl_k3.item()))
                del lp, b
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        wrapper.train()
        if not nlls:
            return None
        return {
            "val_nll": round(sum(nlls) / len(nlls), 4),
            "val_kl_k3": round(sum(kls) / len(kls), 5),
        }

    gas = max(1, args.global_batch // world)
    total_updates = args.epochs * math.ceil(len(local_valid_idxs) / gas)
    if args.max_steps > 0:
        total_updates = min(total_updates, args.max_steps)

    warmup_steps = max(1, int(0.1 * total_updates))

    def lr_scale(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = (step_idx - warmup_steps) / max(1, total_updates - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_scale)
    model.train()
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    global_step = 0
    rng = random.Random(42 + rank)

    # Step-0 baseline val check
    v0 = run_val_eval()
    if v0 is not None:
        v0["step"] = 0
        val_history.append(v0)
        log0(f"[lora-{args.mode}] step 0 val | {v0}")
    if use_dist:
        dist.barrier()

    for ep in range(args.epochs):
        ep_idxs = list(local_valid_idxs)
        rng.shuffle(ep_idxs)
        n_batches = math.ceil(len(ep_idxs) / gas)
        for bi in range(n_batches):
            if args.max_steps > 0 and global_step >= args.max_steps:
                break
            chunk = ep_idxs[bi * gas : (bi + 1) * gas]
            if not chunk:
                break
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            w_sum = sum(float(rows[i].get("weight", 1.0)) for i in chunk)
            denom = torch.tensor(w_sum, device=device, dtype=torch.float32)
            if use_dist:
                dist.all_reduce(denom)
            denom_val = max(float(denom.item()), 1e-8)

            step_loss = 0.0
            step_nll = 0.0
            step_kl = 0.0
            step_clip = 0.0
            for m_i, idx in enumerate(chunk):
                is_last = m_i == (len(chunk) - 1)
                sync_ctx = nullcontext() if (not use_dist or is_last) else model.no_sync()
                b = encode_sample(rows[idx])
                assert b is not None
                with sync_ctx:
                    lp = model(
                        input_ids=b["input_ids"].to(device),
                        attention_mask=b["attention_mask"].to(device),
                        n_prompt=b["n_prompt"],
                        pixel_values=b["pixel_values"].to(device) if "pixel_values" in b else None,
                        image_grid_thw=b["image_grid_thw"].to(device) if "image_grid_thw" in b else None,
                        mm_token_type_ids=b["mm_token_type_ids"].to(device) if "mm_token_type_ids" in b else None,
                    )
                    ref_lp = b["ref_lp"].to(device) if b["ref_lp"] is not None else None
                    loss, nll, kl_k3, cfrac = compute_policy_loss(
                        lp,
                        ref_lp,
                        mode=args.mode,
                        advantage=b["advantage"],
                        kl_beta=args.kl_beta,
                        clip_eps=args.clip_eps,
                        tis_cap=args.tis_cap,
                    )
                    weighted_loss = (b["weight"] / denom_val) * loss
                    weighted_loss.backward()
                step_loss += float(loss.detach().item()) / len(chunk)
                step_nll += float(nll.detach().item()) / len(chunk)
                step_kl += float(kl_k3.detach().item()) / len(chunk)
                step_clip += float(cfrac) / len(chunk)
                del lp, ref_lp, loss, nll, kl_k3, weighted_loss, b
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
            opt.step()
            sched.step()
            global_step += 1
            rec = {
                "step": global_step,
                "epoch": ep + 1,
                "loss": round(step_loss, 4),
                "assistant_nll": round(step_nll, 4),
                "kl_k3": round(step_kl, 5),
                "clip_frac": round(step_clip, 4),
                "grad_norm": round(grad_norm, 4),
                "lr": round(float(sched.get_last_lr()[0]), 8),
                "elapsed_s": round(time.time() - t0, 2),
            }
            history.append(rec)
            log0(f"[lora-{args.mode}] step {global_step}/{total_updates} | {rec}")

            if args.eval_every > 0 and (global_step % args.eval_every == 0 or global_step == total_updates):
                vr = run_val_eval()
                if vr is not None:
                    vr["step"] = global_step
                    val_history.append(vr)
                    log0(f"[lora-{args.mode}] step {global_step} val | {vr}")
                if use_dist:
                    dist.barrier()

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    if use_dist:
        dist.barrier()

    if rank == 0:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(out_dir / "lora_adapter")
        if not args.skip_merge:
            log0(f"[lora-{args.mode}] Merging LoRA adapter into vLLM-ready HF checkpoint at {out_dir}...")
            peft_cpu = peft_model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            merged = peft_cpu.merge_and_unload()
            merged.save_pretrained(out_dir, safe_serialization=True)
            processor.save_pretrained(out_dir)
            for src in Path(args.model_path).iterdir():
                if src.is_file() and not src.name.endswith(".safetensors") and not src.name.endswith(".index.json"):
                    dst = out_dir / src.name
                    if not dst.exists():
                        shutil.copy2(src, dst)
        (out_dir / "rft_train_log.json").write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "kl_beta": args.kl_beta,
                    "lr": args.lr,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "n_raw_rows": len(rows),
                    "n_rank0_valid": len(local_valid_idxs),
                    "world_size": world,
                    "steps": len(history),
                    "history": history,
                    "val_history": val_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log0(f"[lora-{args.mode}] Done -> {out_dir}")

    if use_dist:
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--roots", nargs="+", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-turns-per-ep", type=int, default=16)
    b.add_argument("--max-total-tokens", type=int, default=44000)
    b.add_argument("--recovery-weight", type=float, default=1.5)
    b.add_argument("--mode", choices=["kl_rft", "offline_ppo"], default="kl_rft")
    b.add_argument("--val-frac", type=float, default=0.1)

    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True)
    t.add_argument("--val-dataset", default="")
    t.add_argument("--model-path", required=True)
    t.add_argument("--output-dir", required=True)
    t.add_argument("--mode", choices=["kl_rft", "offline_ppo"], default="kl_rft")
    t.add_argument("--kl-beta", type=float, default=0.05)
    t.add_argument("--clip-eps", type=float, default=0.2)
    t.add_argument("--tis-cap", type=float, default=2.0)
    t.add_argument("--lr", type=float, default=8e-6)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lora-alpha", type=int, default=32)
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--global-batch", type=int, default=16)
    t.add_argument("--ce-chunk", type=int, default=512)
    t.add_argument("--max-steps", type=int, default=80)
    t.add_argument("--max-train-tokens", type=int, default=37000)
    t.add_argument("--eval-every", type=int, default=15)
    t.add_argument("--skip-merge", action="store_true")
    args = ap.parse_args()

    if args.cmd == "build":
        stats = build_rft_dataset(
            args.roots,
            args.out,
            max_turns_per_episode=args.max_turns_per_ep,
            max_total_tokens=args.max_total_tokens,
            recovery_weight=args.recovery_weight,
            mode=args.mode,
            val_frac=args.val_frac,
        )
        print(json.dumps(stats, indent=2))
    else:
        train_rft_lora(args)


if __name__ == "__main__":
    main()
