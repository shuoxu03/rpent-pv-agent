#!/usr/bin/env python3
"""2xL40S (48GB, no-NVLink) LoRA Dual-Clip PPO + Truncated-IS Trainer for AgenticRoboRL.

Why this exists:
  Upstream `AgenticRoboRL/rl/train_rl.py` performs full-parameter FSDP2 PPO on 8x80GB GPUs
  (9B params x 16 bytes = 144GB > 96GB total on 2xL40S).
  This trainer preserves the exact Gate-A prompt-token check, pre-pass log pi_old + Gate-B stats,
  chunked cross-entropy (`--ce_chunk`), and `ppo_token_loss` (dual-clip PPO + TIS), while
  training BF16 PEFT LoRA adapters via lightweight 2-GPU DDP (~26-30GB/GPU, <160MB PCIe sync),
  and exports BOTH the LoRA adapter (`lora_adapter/`) AND a merged vLLM-ready HF checkpoint
  (`output_dir/model.safetensors` + configs) for the next RL round.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image as _Image
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForImageTextToText, AutoProcessor

AGENTIC_RL_DIR = Path(
    os.environ.get("AGENTIC_ROBORL_DIR", "/root/rivermind-data/workspace/AgenticRoboRL")
)
sys.path.insert(0, str(AGENTIC_RL_DIR / "sft"))
sys.path.insert(0, str(AGENTIC_RL_DIR / "rl"))
from chat_dataset import prepare_messages  # noqa: E402
from rl_loss import ppo_token_loss  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True, help="samples.jsonl produced by rl/build_round.py")
    p.add_argument("--model_path", required=True, help="HF checkpoint dir to start from")
    p.add_argument("--ref_files", required=True, help="dir containing config/tokenizer files to copy")
    p.add_argument("--output_dir", required=True, help="merged HF output dir (+ lora_adapter/ subdir)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--global_batch", type=int, default=32)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--eps_low", type=float, default=0.2)
    p.add_argument("--eps_high", type=float, default=0.28)
    p.add_argument("--dual_clip", type=float, default=3.0)
    p.add_argument("--tis_cap", type=float, default=2.0)
    p.add_argument("--ce_chunk", type=int, default=1024)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--dataloader_workers", type=int, default=2)
    p.add_argument("--skip_merge", action="store_true", help="save only lora_adapter/ without merging")
    return p.parse_args()


def _logp_chunked(lm_head, hidden: torch.Tensor, labels: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Compute per-token log p(y_t | h_t) with gradient checkpointing to stay well under 48GB VRAM."""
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


def main() -> None:
    args = parse_args()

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

    rows = [json.loads(line) for line in open(args.samples, encoding="utf-8") if line.strip()]
    N = len(rows)
    if N == 0:
        log0("[rl-lora] 0 samples; copying input weights to output_dir.")
        if rank == 0:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
            for p in Path(args.model_path).iterdir():
                dst = Path(args.output_dir) / p.name
                if not dst.exists():
                    if p.is_dir():
                        shutil.copytree(p, dst)
                    else:
                        shutil.copy2(p, dst)
        if use_dist:
            dist.destroy_process_group()
        return

    processor = AutoProcessor.from_pretrained(args.model_path)

    class RLLoRADataset(torch.utils.data.Dataset):
        def __len__(self):
            return N

        def __getitem__(self, i: int):
            r = rows[i]
            ep = r["episode_dir"]
            rec = json.loads(gzip.decompress(Path(ep, "rl_turns", r["turn_file"]).read_bytes()))
            msgs, images = prepare_messages({"messages": rec["messages"]}, root=ep)
            tools = rec["request"].get("tools")
            prefix = processor.apply_chat_template(
                msgs, tools=tools, add_generation_prompt=True, tokenize=False
            )
            enc = processor(text=[prefix], images=images if images else None, return_tensors="pt")
            p_ids = enc["input_ids"][0]
            ok = p_ids.tolist() == rec["prompt_token_ids"]
            o_ids = torch.tensor(rec["output_token_ids"], dtype=p_ids.dtype)
            out = {
                "input_ids": torch.cat([p_ids, o_ids])[None],
                "attention_mask": torch.ones(1, p_ids.numel() + o_ids.numel(), dtype=torch.long),
                "n_prompt": int(p_ids.numel()),
                "lp_vllm": torch.tensor(rec["output_logprobs"], dtype=torch.float32),
                "advantage": float(r["advantage"]),
                "weight": float(r["weight"]) if ok else 0.0,
                "gate_a_ok": ok,
                "idx": i,
            }
            if images:
                out["pixel_values"] = enc["pixel_values"]
                out["image_grid_thw"] = enc["image_grid_thw"]
                if "mm_token_type_ids" in enc:
                    mm = enc["mm_token_type_ids"][0]
                    out["mm_token_type_ids"] = torch.cat([mm, torch.zeros_like(o_ids)])[None]
            return out

    # Load base model in BF16 (~18.8GB on single L40S 48GB) + attach LoRA to language & linear-attn projections
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Target standard attention + MLP + Qwen3.5 linear-attention projections
    candidate_targets = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkvz", "out_proj",
    ]
    present_suffixes = {n.split(".")[-1] for n, _ in base_model.named_modules()}
    target_modules = [t for t in candidate_targets if t in present_suffixes] or ["q_proj", "v_proj"]

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(base_model, lora_cfg).to(device)
    if rank == 0:
        peft_model.print_trainable_parameters()

    class LoRALogPWrapper(torch.nn.Module):
        """Wrap PEFT model so DDP.forward() runs properly while avoiding full [B, T, V] logits materialization."""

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
            kw: dict = {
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
                out = backbone(**kw)
                hidden = out.last_hidden_state
            else:
                out = self.peft_model(**kw, output_hidden_states=True)
                hidden = out.hidden_states[-1]
            h_out = hidden[:, n_prompt - 1 : -1, :]
            y_out = input_ids[0, n_prompt:]
            lm_head = self.peft_model.base_model.model.lm_head
            return _logp_chunked(lm_head, h_out, y_out, self.ce_chunk)

    wrapper = LoRALogPWrapper(peft_model, args.ce_chunk).to(device)
    model = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=False) if use_dist else wrapper
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    def forward_output_logps(batch: dict, use_ddp_forward: bool = True) -> torch.Tensor:
        fn = model if use_ddp_forward else wrapper
        return fn(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            n_prompt=int(batch["n_prompt"]),
            pixel_values=batch["pixel_values"].to(device) if "pixel_values" in batch else None,
            image_grid_thw=batch["image_grid_thw"].to(device) if "image_grid_thw" in batch else None,
            mm_token_type_ids=batch["mm_token_type_ids"].to(device) if "mm_token_type_ids" in batch else None,
        )

    ds = RLLoRADataset()
    my_indices = list(range(rank, N, world))

    # (1) Pre-pass: log pi_old(token) under starting weights + Gate-A & Gate-B checks
    log0(f"[rl-lora] Pre-pass on {N} samples (world={world}, target_modules={target_modules})...")
    wrapper.eval()
    old_lps: dict[int, torch.Tensor] = {}
    local_valid: list[int] = []
    gate_a_pass = 0
    gate_b_diffs: list[float] = []
    with torch.no_grad():
        for idx in my_indices:
            b = ds[idx]
            if b["gate_a_ok"]:
                gate_a_pass += 1
            lp_old = forward_output_logps(b, use_ddp_forward=False).detach().cpu()
            old_lps[idx] = lp_old
            if b["gate_a_ok"] and float(b["weight"]) > 0.0 and lp_old.numel() > 0:
                local_valid.append(idx)
            if b["lp_vllm"].numel() == lp_old.numel():
                gate_b_diffs.append(float((lp_old - b["lp_vllm"]).abs().mean()))
    log0(f"[rl-lora] Rank0 Gate-A pass: {gate_a_pass}/{len(my_indices)}, valid={len(local_valid)}, mean |logp_old - logp_vllm|={sum(gate_b_diffs)/max(1,len(gate_b_diffs)):.4f}")

    # Balance valid sample count across ranks so DDP never deadlocks on uneven tail batches
    if use_dist:
        cnt_t = torch.tensor(len(local_valid), device=device, dtype=torch.long)
        dist.all_reduce(cnt_t, op=dist.ReduceOp.MIN)
        balanced_cnt = int(cnt_t.item())
        local_valid = local_valid[:balanced_cnt]

    # (2) Dual-clip PPO updates over 1 epoch with DDP no_sync() on accumulation micro-steps
    wrapper.train()
    gas = max(1, args.global_batch // world)
    n_steps = math.ceil(len(local_valid) / gas) if local_valid else 0
    if args.max_steps > 0:
        n_steps = min(n_steps, args.max_steps)

    from contextlib import nullcontext

    history = []
    for step in range(n_steps):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        chunk_idxs = local_valid[step * gas : (step + 1) * gas]
        if not chunk_idxs:
            break
        step_weight_sum = sum(float(rows[i]["weight"]) for i in chunk_idxs)
        denom = torch.tensor(step_weight_sum, device=device, dtype=torch.float32)
        if use_dist:
            dist.all_reduce(denom)
        denom_val = max(float(denom.item()), 1e-8)

        agg = {"loss": 0.0, "clipfrac": 0.0, "approx_kl": 0.0, "ratio_mean": 0.0, "tis_mean": 0.0}
        valid_micros = 0
        for m_i, idx in enumerate(chunk_idxs):
            is_last_micro = m_i == (len(chunk_idxs) - 1)
            sync_ctx = nullcontext() if (not use_dist or is_last_micro) else model.no_sync()
            b = ds[idx]
            w_s = float(b["weight"])
            with sync_ctx:
                lp = forward_output_logps(b, use_ddp_forward=True)
                lp_old = old_lps[idx].to(device)
                lp_vllm = b["lp_vllm"].to(device)
                tok_loss, st = ppo_token_loss(
                    lp, lp_old, lp_vllm, float(b["advantage"]),
                    eps_low=args.eps_low, eps_high=args.eps_high,
                    dual_clip=args.dual_clip, tis_cap=args.tis_cap,
                )
                sample_loss = (w_s / denom_val) * tok_loss.mean()
                sample_loss.backward()
            agg["loss"] += float(sample_loss.detach().item())
            for k in ("clipfrac", "approx_kl", "ratio_mean", "tis_mean"):
                agg[k] += st[k]
            valid_micros += 1

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
        opt.step()
        if valid_micros > 0:
            for k in ("clipfrac", "approx_kl", "ratio_mean", "tis_mean"):
                agg[k] = round(agg[k] / valid_micros, 5)
        rec = {"step": step + 1, "grad_norm": round(grad_norm, 4), "elapsed_s": round(time.time() - t0, 2), **agg}
        history.append(rec)
        log0(f"[rl-lora] step {step + 1}/{n_steps} | {rec}")

    if use_dist:
        dist.barrier()

    if rank == 0:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        lora_dir = out_dir / "lora_adapter"
        peft_model.save_pretrained(lora_dir)
        if not args.skip_merge:
            log0(f"[rl-lora] Merging LoRA adapter into vLLM-ready HF weights at {out_dir}...")
            peft_model_cpu = peft_model.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            merged = peft_model_cpu.merge_and_unload()
            merged.save_pretrained(out_dir, safe_serialization=True)
            processor.save_pretrained(out_dir)
            # Copy any extra template/generation configs from ref_files
            for fname in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
                src = Path(args.ref_files) / fname
                if src.exists() and not (out_dir / fname).exists():
                    shutil.copy2(src, out_dir / fname)
        (out_dir / "round_log.json").write_text(
            json.dumps({"n_samples": N, "steps": len(history), "history": history}, indent=2),
            encoding="utf-8",
        )
        log0(f"[rl-lora] Saved checkpoint to {out_dir}")

    if use_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
