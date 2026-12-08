#!/usr/bin/env python3
"""FastAPI Process Verifier service wrapping Robometer-4B-LIBERO (+ optional LoRA head).

Supports two modes:
  1. GPU mode (default when `--model-path` points to `jesbu1/robometer-4b-fft-libero`):
     Loads Robometer-4B (Qwen3-VL-4B backbone) + optional LoRA calibration adapter on GPU 1,
     predicting dense per-frame progress [0, 1], success probability, and 4-class failure code.
  2. Mock mode (`--mock`):
     Deterministic lightweight image-motion + proprioception verifier for CPU unit testing.
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

# Unsloth performs a strict minor-version check on torch/torchvision even for compatible cu132 builds
os.environ.setdefault("UNSLOTH_SKIP_TORCHVISION_CHECK", "1")

import numpy as np
import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel

# Allow importing skill_api.protocol when run standalone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skill_api.protocol import FailureCode  # noqa: E402
from verifier.client import diagnose_failure_from_signals  # noqa: E402


class VerifyRequest(BaseModel):
    instruction: str
    frames_b64: list[str]
    diagnostics: dict[str, Any] = {}


class VerifyResponse(BaseModel):
    progress: float
    progress_trace: list[float]
    success_prob: float
    failure_code: str
    confidence: float
    latency_ms: float
    backend: str


def _decode_frames(frames_b64: list[str]) -> list[np.ndarray]:
    out = []
    for b64 in frames_b64:
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        out.append(np.asarray(img, dtype=np.uint8))
    return out


class MockVerifierEngine:
    """Deterministic CPU verifier for unit tests and dry-runs."""

    def predict(self, instruction: str, frames: list[np.ndarray], diagnostics: dict[str, Any]) -> dict[str, Any]:
        # Derive monotonic or flat progress from pixel deltas + proprioception diagnostics
        if len(frames) < 2:
            p = float(diagnostics.get("mock_progress", 0.1))
            trace = [p]
        else:
            diffs = [
                float(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)).mean()) / 255.0
                for i in range(1, len(frames))
            ]
            cum = np.cumsum(diffs)
            scale = float(diagnostics.get("mock_progress_scale", 4.0))
            trace = [round(float(min(0.98, 0.05 + c * scale)), 4) for c in cum]
            if "mock_progress" in diagnostics:
                trace[-1] = float(diagnostics["mock_progress"])
            p = trace[-1]

        success_prob = float(np.clip((p - 0.5) * 2.0, 0.0, 1.0))
        code = FailureCode.NONE
        if p < 0.75:
            code, _ = diagnose_failure_from_signals(
                skill_name=str(diagnostics.get("skill_name", "pick")),
                progress_trace=trace,
                diagnostics=diagnostics,
            )
        return {
            "progress": round(p, 4),
            "progress_trace": trace,
            "success_prob": round(success_prob, 4),
            "failure_code": code.value,
            "confidence": 0.85,
            "backend": "mock",
        }


class RobometerVerifierEngine:
    """Loads Robometer-4B-LIBERO (and optional LoRA failure-diagnosis calibration adapter)."""

    def __init__(self, model_path: str, lora_path: str = "", robometer_repo: str = ""):
        if robometer_repo and robometer_repo not in sys.path:
            sys.path.insert(0, robometer_repo)
        import torch
        from robometer.data.dataset_types import ProgressSample
        from robometer.data.datasets.helpers import create_trajectory_from_dict
        from robometer.evals.eval_server import forward_model
        from robometer.models.utils import convert_bins_to_continuous
        from robometer.utils.save import load_model_from_hf
        from robometer.utils.setup_utils import setup_batch_collator

        self.torch = torch
        self.ProgressSample = ProgressSample
        self.create_trajectory_from_dict = create_trajectory_from_dict
        self.forward_model = forward_model
        self.convert_bins_to_continuous = convert_bins_to_continuous
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.exp_cfg, self.tokenizer, self.processor, self.model = load_model_from_hf(
            model_path=model_path,
            device=self.device,
        )
        if lora_path and Path(lora_path).exists():
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            self.model = self.model.merge_and_unload()
        self.model.eval()
        self.batch_collator = setup_batch_collator(
            processor=self.processor,
            tokenizer=self.tokenizer,
            cfg=self.exp_cfg,
            is_eval=True,
        )
        loss_cfg = getattr(self.exp_cfg, "loss", None)
        self.is_discrete_mode = str(getattr(loss_cfg, "progress_loss_type", "")).lower() == "discrete"
        self._lock = threading.Lock()

    def predict(self, instruction: str, frames: list[np.ndarray], diagnostics: dict[str, Any]) -> dict[str, Any]:
        torch = self.torch
        with self._lock:
            arr = np.stack(frames, axis=0)  # [T, H, W, 3] uint8
            traj = self.create_trajectory_from_dict(
                {"task": instruction},
                overrides={"frames": arr, "frames_shape": tuple(arr.shape)},
            )
            sample = self.ProgressSample(trajectory=traj)
            batch = self.batch_collator([sample])
            progress_inputs = batch.get("progress_inputs", batch)
            progress_inputs = {
                k: v.to(self.device) if torch.is_tensor(v) else v
                for k, v in progress_inputs.items()
            }

            with torch.inference_mode(), torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                model_output, _ = self.forward_model(self.model, progress_inputs, sample_type="progress")

            raw_prog = getattr(model_output, "progress_logits", None)
            if isinstance(raw_prog, dict):
                raw_prog = raw_prog.get("A")
            if torch.is_tensor(raw_prog):
                t_prog = raw_prog.detach().cpu().float()
                if self.is_discrete_mode or (t_prog.ndim >= 2 and t_prog.shape[-1] > 1 and t_prog.ndim == 3):
                    seq = t_prog[0] if t_prog.ndim == 3 else t_prog
                    probs = self.convert_bins_to_continuous(seq)
                else:
                    probs = t_prog
                trace = [round(float(x), 4) for x in probs.reshape(-1).tolist()]
            elif raw_prog is not None:
                trace = [round(float(x), 4) for x in np.asarray(raw_prog).reshape(-1).tolist()]
            else:
                trace = [0.0]
            trace = [float(np.clip(x, 0.0, 1.0)) for x in trace] or [0.0]
            final_p = trace[-1]

            succ_raw = getattr(model_output, "success_logits", None)
            if isinstance(succ_raw, dict):
                succ_raw = succ_raw.get("A")
            if torch.is_tensor(succ_raw):
                success_prob = float(torch.sigmoid(succ_raw.detach().cpu().float()).reshape(-1)[-1].item())
            else:
                success_prob = float(np.clip((final_p - 0.55) / 0.4, 0.0, 1.0))

            del progress_inputs, model_output
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        code, _ = diagnose_failure_from_signals(
            skill_name=str(diagnostics.get("skill_name", "pick")),
            progress_trace=trace,
            diagnostics=diagnostics,
        )
        return {
            "progress": round(final_p, 4),
            "progress_trace": trace,
            "success_prob": round(success_prob, 4),
            "failure_code": code.value,
            "confidence": round(float(max(success_prob, 1.0 - success_prob)), 4),
            "backend": "robometer-4b",
        }


def build_app(engine: Any) -> FastAPI:
    app = FastAPI(title="RPent Process Verifier Service")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "backend": getattr(engine, "__class__", type(engine)).__name__}

    @app.post("/verify", response_model=VerifyResponse)
    def verify(req: VerifyRequest) -> VerifyResponse:
        t0 = time.perf_counter()
        frames = _decode_frames(req.frames_b64)
        res = engine.predict(req.instruction, frames, req.diagnostics)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return VerifyResponse(
            progress=res["progress"],
            progress_trace=res["progress_trace"],
            success_prob=res["success_prob"],
            failure_code=res["failure_code"],
            confidence=res["confidence"],
            latency_ms=lat_ms,
            backend=res["backend"],
        )

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("ROBOMETER_CHECKPOINT", ""))
    ap.add_argument("--lora-path", default=os.environ.get("ROBOMETER_LORA_PATH", ""))
    ap.add_argument("--robometer-repo", default="/root/rivermind-data/workspace/robometer")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18500)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    if args.mock or not args.model_path:
        engine: Any = MockVerifierEngine()
    else:
        engine = RobometerVerifierEngine(args.model_path, args.lora_path, args.robometer_repo)

    app = build_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
