"""Unified multi-policy Skill API adapter for RPent (Pi0.5, ACT/Diffusion Policy, Mock).

Exposes the exact `predict_action_batch(obs, mode="eval")` contract expected by
RPent's `LiberoPrimitives`, allowing zero-friction benchmarking of heterogeneous
low-level policies under the exact same Agent Harness (JD #3).
"""
from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from typing import Any

import numpy as np
from PIL import Image


def _encode_image_b64(arr: np.ndarray) -> str:
    img = np.asarray(arr)
    if img.ndim == 4:
        img = img[0]
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0 if img.max() <= 1.0 else img, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class HttpGenericPolicyClient:
    """HTTP adapter for any external ACT / Diffusion Policy / OpenVLA-OFT skill server.

    Protocol: POST <url>/predict with JSON:
      {"instruction": str, "main_image_b64": str, "wrist_image_b64": str | None, "state": list[float]}
    Returns JSON:
      {"actions": [[dx, dy, dz, drx, dry, drz, grip], ...], "latency_ms": float}
    """

    def __init__(self, endpoint_url: str, policy_name: str = "dp_act", timeout_s: float = 30.0):
        self.endpoint_url = endpoint_url.rstrip("/")
        self.policy_name = policy_name
        self.timeout_s = timeout_s
        self.call_latencies_ms: list[float] = []

    def predict_action_batch(self, obs: dict[str, Any], mode: str = "eval") -> tuple[np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        instr = obs.get("task_descriptions", "")
        if isinstance(instr, (list, tuple)):
            instr = str(instr[0]) if instr else ""
        payload: dict[str, Any] = {
            "instruction": str(instr),
            "mode": mode,
            "policy_name": self.policy_name,
            "state": np.asarray(obs["states"], dtype=np.float32).reshape(-1).tolist(),
            "main_image_b64": _encode_image_b64(obs["main_images"]),
        }
        if obs.get("wrist_images") is not None:
            payload["wrist_image_b64"] = _encode_image_b64(obs["wrist_images"])
        req = urllib.request.Request(
            f"{self.endpoint_url}/predict",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        actions = np.asarray(data["actions"], dtype=np.float32)
        if actions.ndim == 2:
            actions = actions[None, ...]  # [B=1, chunk, act_dim]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        self.call_latencies_ms.append(lat_ms)
        return actions, {"policy": self.policy_name, "latency_ms": lat_ms}


class SkillPolicyRouter:
    """Routes `predict_action_batch` calls across registered low-level policies and tracks latency."""

    def __init__(self, primary_client: Any, primary_name: str = "pi05"):
        self._policies: dict[str, Any] = {primary_name: primary_client}
        self._active: str = primary_name
        self.stats: dict[str, dict[str, float]] = {
            primary_name: {"calls": 0, "total_ms": 0.0}
        }

    def register(self, name: str, client: Any) -> None:
        self._policies[name] = client
        self.stats.setdefault(name, {"calls": 0, "total_ms": 0.0})

    @property
    def active_name(self) -> str:
        return self._active

    def select(self, name: str) -> str:
        if name not in self._policies:
            raise KeyError(f"Unknown policy '{name}'. Registered: {sorted(self._policies)}")
        self._active = name
        return self._active

    def predict_action_batch(self, obs: dict[str, Any], mode: str = "eval") -> tuple[Any, dict[str, Any]]:
        t0 = time.perf_counter()
        client = self._policies[self._active]
        actions, info = client.predict_action_batch(obs, mode=mode)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        st = self.stats[self._active]
        st["calls"] += 1
        st["total_ms"] += lat_ms
        meta = dict(info) if isinstance(info, dict) else {}
        meta["skill_policy"] = self._active
        meta["skill_latency_ms"] = round(lat_ms, 2)
        return actions, meta

    def summary(self) -> dict[str, Any]:
        out = {}
        for name, st in self.stats.items():
            calls = int(st["calls"])
            out[name] = {
                "calls": calls,
                "mean_latency_ms": round(st["total_ms"] / calls, 2) if calls else 0.0,
                "total_ms": round(st["total_ms"], 1),
            }
        return out
