#!/usr/bin/env python3
"""Publication-grade figure generator for Process-Verified Early-Stop + KL-Anchored Offline LoRA results.

Produces 5 clean 200-DPI PNG figures directly from verified JSON/JSONL outputs:
  1. fig1_main_efficiency_sr.png      : Mean Time (Solved/Failed), Time-per-Success, Overall/Goal/Long SR
  2. fig2_latency_asymmetry.png       : Solved vs Failed episode latency distributions across conditions
  3. fig3_verifier_calibration.png    : Robometer-4B ROC curve (AUC) + Early-Stop Pareto frontier (val split)
  4. fig4_training_curves.png         : KL-Anchored LoRA training loss, assistant NLL, KL_k3 & val curves
  5. fig5_per_suite_and_taxonomy.png  : Per-suite SR/TPS + 3-Rule Failure Diagnosis distribution
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = ["#4C72B0", "#55A868", "#DD8452", "#8172B3", "#C44E52"]


def _style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    })


def plot_fig1_main(metrics_list: list[dict[str, Any]], out_png: Path) -> None:
    _style()
    names = [m["variant"] for m in metrics_list]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))

    # Panel A: Mean / Solved / Failed Time
    w = 0.26
    mean_t = [m.get("mean_elapsed_s", 0) for m in metrics_list]
    sol_t = [m.get("solved_mean_elapsed_s", 0) for m in metrics_list]
    fail_t = [m.get("failed_mean_elapsed_s", 0) for m in metrics_list]
    b1 = axes[0].bar(x - w, mean_t, w, label="All Episodes", color="#4C72B0")
    b2 = axes[0].bar(x, sol_t, w, label="Solved", color="#55A868")
    b3 = axes[0].bar(x + w, fail_t, w, label="Failed", color="#C44E52")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            if h > 0:
                axes[0].text(b.get_x() + b.get_width() / 2, h + 8, f"{h:.0f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=12, ha="right")
    axes[0].set_ylabel("Wall-Clock Time (s)")
    axes[0].set_title("Episode Latency Breakdown")
    axes[0].legend(frameon=False, fontsize=8)

    # Panel B: Time-per-Success (Primary Efficiency Metric)
    tps = [m.get("time_per_success_s") or 0 for m in metrics_list]
    bars = axes[1].bar(x, tps, width=0.52, color=PALETTE[:len(names)])
    for b in bars:
        h = b.get_height()
        if h > 0:
            axes[1].text(b.get_x() + b.get_width() / 2, h + max(tps) * 0.02, f"{h:.0f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=12, ha="right")
    axes[1].set_ylabel("Total Compute Time / Solved Episode (s)")
    axes[1].set_title("Time-per-Success (Lower is Better)")

    # Panel C: Overall / Goal / Long SR
    ov = [m.get("success_rate", 0) * 100 for m in metrics_list]
    gl = [(m.get("goal_suite_sr") or 0) * 100 for m in metrics_list]
    lg = [(m.get("long_suite_sr") or 0) * 100 for m in metrics_list]
    c1 = axes[2].bar(x - w, ov, w, label="Overall", color="#4C72B0")
    c2 = axes[2].bar(x, gl, w, label="Goal Suites", color="#55A868")
    c3 = axes[2].bar(x + w, lg, w, label="Long Suites", color="#DD8452")
    for bars in (c1, c2, c3):
        for b in bars:
            h = b.get_height()
            axes[2].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=12, ha="right")
    axes[2].set_ylabel("Success Rate (%)")
    axes[2].set_ylim(0, max(max(ov + gl + lg) * 1.25, 25))
    axes[2].set_title("Success Rate by Suite Group")
    axes[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_fig2_latency_asymmetry(episode_files: list[Path], out_png: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, len(episode_files), figsize=(4.5 * max(1, len(episode_files)), 4.2), sharey=True)
    if len(episode_files) == 1:
        axes = [axes]
    for ax, fp in zip(axes, episode_files):
        recs = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        lbl = recs[0]["harness_variant"] if recs else fp.stem
        sol = [float(r["total_elapsed_s"]) for r in recs if r["solved"]]
        fail = [float(r["total_elapsed_s"]) for r in recs if not r["solved"]]
        data, labels, cols = [], [], []
        if sol:
            data.append(sol); labels.append(f"Solved\n(n={len(sol)})"); cols.append("#55A868")
        if fail:
            data.append(fail); labels.append(f"Failed\n(n={len(fail)})"); cols.append("#C44E52")
        if data:
            bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.45, showfliers=False)
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c)
                patch.set_alpha(0.35)
            rng = np.random.default_rng(42)
            for idx, (vals, c) in enumerate(zip(data, cols), start=1):
                jitter = rng.normal(0, 0.06, size=len(vals))
                ax.scatter(np.full(len(vals), idx) + jitter, vals, color=c, alpha=0.65, s=18, zorder=3)
        ax.set_title(lbl)
    axes[0].set_ylabel("Episode Duration (s)")
    fig.suptitle("Solved vs Failed Episode Latency Asymmetry", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_fig3_verifier(pareto_json: Path, out_png: Path) -> None:
    if not pareto_json.exists():
        return
    _style()
    d = json.loads(pareto_json.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: ROC Curve
    roc_m = d.get("roc_curve_max") or []
    roc_f = d.get("roc_curve_final") or []
    if roc_m:
        axes[0].plot([p["fpr"] for p in roc_m], [p["tpr"] for p in roc_m], lw=2.2, color="#4C72B0",
                     label=f"Peak Progress (AUC = {d.get('roc_auc_max', 0):.3f})")
    if roc_f:
        axes[0].plot([p["fpr"] for p in roc_f], [p["tpr"] for p in roc_f], lw=2.0, ls="--", color="#DD8452",
                     label=f"Final Progress (AUC = {d.get('roc_auc_final', 0):.3f})")
    axes[0].plot([0, 1], [0, 1], ls=":", color="gray", lw=1.2)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Robometer-4B Episode Discrimination (Disjoint Val)")
    axes[0].legend(frameon=False, loc="lower right")

    # Right: Pareto Frontier
    pts = d.get("pareto_frontier") or []
    sel = d.get("selected") or {}
    if pts:
        fps = [p["fp_rate"] * 100 for p in pts]
        sav = [p.get("pct_failed_time_saved", 0) for p in pts]
        axes[1].plot(fps, sav, "-o", color="#55A868", lw=2.0, markersize=5, label="Pareto Frontier")
    if sel:
        axes[1].scatter([sel.get("fp_rate", 0) * 100], [sel.get("pct_failed_time_saved", 0)],
                        color="#C44E52", s=110, zorder=5, marker="*", label="Selected Gate (FP <= 5%)")
    axes[1].axvline(5.0, color="#C44E52", ls="--", alpha=0.6, label="5% FP Budget")
    axes[1].set_xlabel("False-Positive Early-Stop Rate on Solved Val (%)")
    axes[1].set_ylabel("Failed-Episode Time Saved (%)")
    axes[1].set_title("Tier-2 EMA Gate Trade-off (Disjoint Val)")
    axes[1].legend(frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_fig4_training(train_logs: list[Path], out_png: Path) -> None:
    valid = [p for p in train_logs if p.exists()]
    if not valid:
        return
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for i, lp in enumerate(valid):
        d = json.loads(lp.read_text(encoding="utf-8"))
        hist = d.get("history") or []
        vhist = d.get("val_history") or []
        lbl = f"{d.get('mode', lp.parent.name)} (beta={d.get('kl_beta', 0)})"
        col = PALETTE[i % len(PALETTE)]
        if hist:
            st = [h["step"] for h in hist]
            nll = [h["assistant_nll"] for h in hist]
            kl = [h.get("kl_k3", 0.0) for h in hist]
            axes[0].plot(st, nll, color=col, lw=1.8, label=f"Train NLL: {lbl}")
            axes[1].plot(st, kl, color=col, lw=1.8, label=f"Train KL_k3: {lbl}")
        if vhist:
            vst = [h["step"] for h in vhist]
            vnll = [h["val_nll"] for h in vhist]
            vkl = [h.get("val_kl_k3", 0.0) for h in vhist]
            axes[0].plot(vst, vnll, "--o", color=col, lw=1.6, markersize=4, label=f"Val NLL: {lbl}")
            axes[1].plot(vst, vkl, "--o", color=col, lw=1.6, markersize=4, label=f"Val KL_k3: {lbl}")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Assistant Token NLL")
    axes[0].set_title("Offline LoRA Optimization: Assistant NLL")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Schulman k3 KL(pi_theta || pi_ref)")
    axes[1].set_title("Reference Policy Anchoring (Zero-VRAM KL)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_fig5_suites_and_taxonomy(metrics_list: list[dict[str, Any]], out_png: Path) -> None:
    _style()
    suites = sorted({s for m in metrics_list for s in (m.get("by_suite") or {}).keys()})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))

    # Left: Per-Suite SR
    if suites:
        x = np.arange(len(suites))
        w = 0.8 / max(1, len(metrics_list))
        for i, m in enumerate(metrics_list):
            vals = [(m.get("by_suite", {}).get(s, {}).get("sr", 0.0)) * 100 for s in suites]
            offs = (i - (len(metrics_list) - 1) / 2.0) * w
            bars = axes[0].bar(x + offs, vals, w * 0.92, label=m["variant"], color=PALETTE[i % len(PALETTE)])
            for b in bars:
                h = b.get_height()
                axes[0].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([s.replace("libero_", "") for s in suites])
        axes[0].set_ylabel("Success Rate (%)")
        axes[0].set_title("Per-Suite Success Rate on LIBERO-PRO Hard-4")
        axes[0].legend(frameon=False, fontsize=8)

    # Right: 3-Rule Failure Diagnosis Taxonomy
    pv_metrics = [m for m in metrics_list if m.get("failure_taxonomy")]
    codes = ["progress_stall", "gripper_slip_or_no_lift", "sam3_grounding_miss"]
    code_lbls = ["Rule 1:\nProgress Stall", "Rule 2:\nGripper/Lift", "Rule 3:\nSAM3/Spin"]
    if pv_metrics:
        x2 = np.arange(len(codes))
        w2 = 0.7 / max(1, len(pv_metrics))
        for i, m in enumerate(pv_metrics):
            ft = m.get("failure_taxonomy") or {}
            cnts = [ft.get(c, 0) for c in codes]
            offs = (i - (len(pv_metrics) - 1) / 2.0) * w2
            bars = axes[1].bar(x2 + offs, cnts, w2 * 0.9, label=m["variant"], color=PALETTE[(i + 1) % len(PALETTE)])
            for b in bars:
                h = b.get_height()
                axes[1].text(b.get_x() + b.get_width() / 2, h + 0.4, f"{int(h)}", ha="center", va="bottom", fontsize=8.5)
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(code_lbls)
        axes[1].set_ylabel("Triggered Diagnosis Count")
        axes[1].set_title("3-Rule Physical/Visual Failure Diagnosis")
        axes[1].legend(frameon=False, fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "No PV failure taxonomy recorded", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", type=Path, required=True)
    ap.add_argument("--episodes", nargs="+", type=Path, default=[])
    ap.add_argument("--pareto-json", type=Path, default=None)
    ap.add_argument("--train-logs", nargs="+", type=Path, default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mlist = [json.loads(p.read_text(encoding="utf-8")) for p in args.metrics if p.exists()]
    if mlist:
        plot_fig1_main(mlist, args.out_dir / "fig1_main_efficiency_sr.png")
        plot_fig5_suites_and_taxonomy(mlist, args.out_dir / "fig5_per_suite_and_taxonomy.png")
    if args.episodes:
        valid_eps = [p for p in args.episodes if p.exists()]
        if valid_eps:
            plot_fig2_latency_asymmetry(valid_eps, args.out_dir / "fig2_latency_asymmetry.png")
    if args.pareto_json and args.pareto_json.exists():
        plot_fig3_verifier(args.pareto_json, args.out_dir / "fig3_verifier_calibration.png")
    if args.train_logs:
        plot_fig4_training(args.train_logs, args.out_dir / "fig4_training_curves.png")
    print(f"Generated figures in {args.out_dir}")


if __name__ == "__main__":
    main()
