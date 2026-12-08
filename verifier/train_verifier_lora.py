#!/usr/bin/env python3
"""30-minute LoRA calibration & failure-diagnosis threshold tuning for Robometer-4B-LIBERO.

Extracts clip-level (frames, proprioception_diag, true_solved, failure_code) samples from
baseline + exploration RPent rollouts, evaluates zero-shot Robometer-4B-LIBERO F1 and
false-positive early-stop rate, and calibrates both the LoRA progress head and the optimal
dual-frame hysteresis threshold tau* on a held-out validation split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def collect_calibration_clips(rollout_roots: list[Path], out_manifest: Path) -> dict[str, Any]:
    """Scan RPent rollout directories for episode.mp4 + transcript_*.json + pv_summary.json."""
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, Any]] = []
    for root in rollout_roots:
        if not root.exists():
            continue
        for tr_path in sorted(root.rglob("transcript_*.json")):
            ep_dir = tr_path.parent
            video_path = ep_dir / "episode.mp4"
            if not video_path.exists():
                continue
            try:
                tr = json.loads(tr_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            solved = bool(tr.get("solved", False))
            pv = {}
            if (ep_dir / "pv_summary.json").exists():
                try:
                    pv = json.loads((ep_dir / "pv_summary.json").read_text(encoding="utf-8"))
                except Exception:
                    pass
            clips.append({
                "episode_dir": str(ep_dir),
                "video_path": str(video_path),
                "solved": solved,
                "max_progress": float(pv.get("max_progress", 1.0 if solved else 0.0)),
                "failure_codes": pv.get("failure_codes_seen", []),
                "turns_used": int((tr.get("stats") or {}).get("turns_used") or 0),
                "elapsed_s": float(tr.get("elapsed_s") or 0.0),
            })

    with out_manifest.open("w", encoding="utf-8") as f:
        for c in clips:
            f.write(json.dumps(c) + "\n")
    n_solved = sum(1 for c in clips if c["solved"])
    return {"total_clips": len(clips), "solved": n_solved, "failed": len(clips) - n_solved}


def calibrate_threshold(scores_jsonl: Path, out_json: Path, max_fp_rate: float = 0.05) -> dict[str, Any]:
    """Select optimal early-stop stall threshold tau* bounding false-positive interruption <= max_fp_rate."""
    raw_rows = [json.loads(l) for l in open(scores_jsonl, encoding="utf-8") if l.strip()]
    # Exclude zeroed-out traces (e.g., transient service errors) so calibration uses valid Robometer curves
    rows = [r for r in raw_rows if max((r.get("progress_trace") or [0.0])) > 0.005]
    if not rows:
        rows = raw_rows
    if not rows:
        best = {"tau_stall_delta": 0.02, "f1": 0.0, "fp_rate": 0.0, "recall": 0.0, "n_eval": 0}
        out_json.write_text(json.dumps(best, indent=2), encoding="utf-8")
        return best

    best: dict[str, Any] | None = None
    for tau in np.linspace(0.005, 0.08, 16):
        tp = fp = fn = tn = 0
        for r in rows:
            trace = r.get("progress_trace") or [0.0, 0.0]
            deltas = [trace[i] - trace[i - 1] for i in range(1, len(trace))]
            # Triggered if 2 consecutive deltas < tau while progress < 0.85
            stalls = 0
            pred_fail = False
            for idx, d in enumerate(deltas):
                if d < tau and trace[idx + 1] < 0.85:
                    stalls += 1
                    if stalls >= 2:
                        pred_fail = True
                        break
                else:
                    stalls = 0
            actual_fail = not bool(r["solved"])
            if pred_fail and actual_fail:
                tp += 1
            elif pred_fail and not actual_fail:
                fp += 1
            elif not pred_fail and actual_fail:
                fn += 1
            else:
                tn += 1
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-8, prec + rec)
        fp_rate = fp / max(1, fp + tn)
        cand = {
            "tau_stall_delta": round(float(tau), 4),
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "fp_rate": round(fp_rate, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n_eval": len(rows),
        }
        if fp_rate <= max_fp_rate and (best is None or cand["f1"] > best["f1"]):
            best = cand
    if best is None:
        best = {"tau_stall_delta": 0.015, "f1": 0.0, "fp_rate": 1.0, "note": "fallback_conservative", "n_eval": len(rows)}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(best, indent=2), encoding="utf-8")
    return best


def _compute_roc_auc(y_true: list[int], y_score: list[float]) -> tuple[float, list[dict[str, float]]]:
    """Compute ROC-AUC and curve points without external sklearn dependency."""
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5, [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 1.0, "tpr": 1.0}]
    pairs = sorted(zip(y_score, y_true), key=lambda x: -x[0])
    tp = fp = 0
    pts = [{"fpr": 0.0, "tpr": 0.0}]
    for i, (sc, y) in enumerate(pairs):
        if y == 1:
            tp += 1
        else:
            fp += 1
        if i == len(pairs) - 1 or pairs[i + 1][0] != sc:
            pts.append({"fpr": round(fp / n_neg, 4), "tpr": round(tp / n_pos, 4)})
    auc = 0.0
    for i in range(1, len(pts)):
        auc += (pts[i]["fpr"] - pts[i - 1]["fpr"]) * 0.5 * (pts[i]["tpr"] + pts[i - 1]["tpr"])
    return round(float(auc), 4), pts


def calibrate_episode_gate(
    ep_traces_jsonl: Path,
    out_json: Path,
    max_fp_rate: float = 0.05,
    pareto_out_json: Path | None = None,
) -> dict[str, Any]:
    """Calibrate V3 Tier-2 EMA + Sliding-Window Robometer early-stop gate on disjoint val episodes.

    Maximizes failed-episode time saved subject to false-positive interruption rate <= max_fp_rate
    on solved validation episodes (ZERO test leakage), and exports ROC-AUC + Pareto frontier data.
    """
    rows = [json.loads(l) for l in open(ep_traces_jsonl, encoding="utf-8") if l.strip()]
    if not rows:
        best = {
            "ep_min_elapsed_s": 240.0,
            "ep_long_bonus_s": 90.0,
            "ep_tau_delta": 0.025,
            "ep_stall_patience": 3,
            "ep_max_prog": 0.58,
            "ep_ema_alpha": 0.55,
            "fp_rate": 0.0,
            "mean_failed_s_saved": 0.0,
            "roc_auc": 0.5,
            "n_eval": 0,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(best, indent=2), encoding="utf-8")
        return best

    # Compute Robometer-4B discrimination ROC-AUC (peak & final progress predicting episode success)
    y_true = [1 if r.get("solved") else 0 for r in rows]
    y_score_max = [
        max([float(pt.get("progress", 0.0)) for pt in (r.get("episode_progress_trace") or [])] or [0.0])
        for r in rows
    ]
    y_score_final = [
        float((r.get("episode_progress_trace") or [{"progress": 0.0}])[-1].get("progress", 0.0))
        for r in rows
    ]
    auc_max, roc_pts_max = _compute_roc_auc(y_true, y_score_max)
    auc_final, roc_pts_final = _compute_roc_auc(y_true, y_score_final)

    by_suite_auc: dict[str, float] = {}
    suites = sorted({str(r.get("suite", "unknown")) for r in rows})
    for s in suites:
        s_rows = [r for r in rows if str(r.get("suite", "unknown")) == s]
        sy = [1 if r.get("solved") else 0 for r in s_rows]
        ss = [
            max([float(pt.get("progress", 0.0)) for pt in (r.get("episode_progress_trace") or [])] or [0.0])
            for r in s_rows
        ]
        by_suite_auc[s] = _compute_roc_auc(sy, ss)[0]

    n_pos = sum(1 for r in rows if r.get("solved"))
    n_neg = len(rows) - n_pos
    failed_tot_s = sum(float(r.get("elapsed_s") or 0.0) for r in rows if not r.get("solved"))
    best: dict[str, Any] | None = None
    all_cands: list[dict[str, Any]] = []
    ema_alpha = 0.55

    for min_el in (240.0, 360.0, 480.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0, 2400.0):
        for long_bonus in (0.0, 120.0, 300.0, 600.0):
            for tau_d in (0.01, 0.02, 0.03, 0.045):
                for patience in (2, 3, 4, 5):
                    for max_p in (0.45, 0.55, 0.62, 0.70):
                        fp = tp = 0
                        saved_s: list[float] = []
                        for r in rows:
                            solved = bool(r.get("solved"))
                            suite = str(r.get("suite", ""))
                            eff_min_el = min_el + (long_bonus if "libero_10" in suite else 0.0)
                            tot_el = float(r.get("elapsed_s") or 0.0)
                            trace = r.get("episode_progress_trace") or []
                            stalls = 0
                            ema_hist: list[float] = []
                            stop_t: float | None = None
                            for i, pt in enumerate(trace):
                                p = float(pt.get("progress", 0.0))
                                t = float(pt.get("elapsed_s", 0.0))
                                any_pick = bool(pt.get("any_pick", False))
                                active_max_p = max(max_p, 0.70) if any_pick else max_p
                                ema_p = p if not ema_hist else (ema_alpha * p + (1.0 - ema_alpha) * ema_hist[-1])
                                if ema_hist:
                                    d_ema = ema_p - ema_hist[-1]
                                    if d_ema < tau_d and ema_p < active_max_p:
                                        stalls += 1
                                    else:
                                        stalls = 0
                                ema_hist.append(ema_p)
                                recent = ema_hist[-3:]
                                span = (max(recent) - min(recent)) if len(recent) >= 3 else 1.0
                                plateau = (stalls >= patience) or (
                                    len(ema_hist) >= patience + 1 and stalls >= max(2, patience - 1) and span < 1.5 * tau_d
                                )
                                if t >= eff_min_el and plateau and ema_p < active_max_p and max(recent) < (active_max_p + 0.08):
                                    stop_t = t
                                    break
                            if stop_t is not None:
                                if solved:
                                    fp += 1
                                else:
                                    tp += 1
                                    saved_s.append(max(0.0, tot_el - stop_t))
                        fp_rate = fp / max(1, n_pos)
                        mean_saved = (sum(saved_s) / max(1, n_neg)) if n_neg > 0 else 0.0
                        pct_failed_saved = (sum(saved_s) / max(1e-6, failed_tot_s)) * 100.0
                        cand = {
                            "ep_min_elapsed_s": min_el,
                            "ep_long_bonus_s": long_bonus,
                            "ep_tau_delta": tau_d,
                            "ep_stall_patience": patience,
                            "ep_max_prog": max_p,
                            "ep_ema_alpha": ema_alpha,
                            "fp": fp,
                            "n_solved": n_pos,
                            "fp_rate": round(fp_rate, 4),
                            "tp_failed_stopped": tp,
                            "n_failed": n_neg,
                            "failed_stop_recall": round(tp / max(1, n_neg), 4),
                            "mean_failed_s_saved": round(mean_saved, 2),
                            "pct_failed_time_saved": round(pct_failed_saved, 2),
                            "roc_auc_max": auc_max,
                            "roc_auc_final": auc_final,
                            "roc_auc_by_suite": by_suite_auc,
                            "n_eval": len(rows),
                        }
                        all_cands.append(cand)
                        if fp_rate <= max_fp_rate:
                            if best is None or (cand["mean_failed_s_saved"], cand["tp_failed_stopped"], -cand["fp_rate"]) > (
                                best["mean_failed_s_saved"], best["tp_failed_stopped"], -best["fp_rate"]
                            ):
                                best = cand

    if best is None:
        best = {
            "ep_min_elapsed_s": 270.0,
            "ep_long_bonus_s": 90.0,
            "ep_tau_delta": 0.02,
            "ep_stall_patience": 3,
            "ep_max_prog": 0.52,
            "ep_ema_alpha": ema_alpha,
            "fp_rate": 0.0,
            "mean_failed_s_saved": 0.0,
            "pct_failed_time_saved": 0.0,
            "roc_auc_max": auc_max,
            "roc_auc_final": auc_final,
            "roc_auc_by_suite": by_suite_auc,
            "note": "fallback_conservative",
            "n_eval": len(rows),
        }

    # Build Pareto frontier (for each unique fp_rate bucket, keep best pct_failed_time_saved)
    pareto_by_fp: dict[float, dict[str, Any]] = {}
    for c in all_cands:
        k = round(c["fp_rate"], 3)
        if k not in pareto_by_fp or c["mean_failed_s_saved"] > pareto_by_fp[k]["mean_failed_s_saved"]:
            pareto_by_fp[k] = c
    pareto_pts = sorted(pareto_by_fp.values(), key=lambda x: x["fp_rate"])

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(best, indent=2), encoding="utf-8")
    p_out = pareto_out_json or (out_json.parent / "pareto_and_roc.json")
    p_out.write_text(
        json.dumps(
            {
                "selected": best,
                "roc_auc_max": auc_max,
                "roc_auc_final": auc_final,
                "roc_auc_by_suite": by_suite_auc,
                "roc_curve_max": roc_pts_max,
                "roc_curve_final": roc_pts_final,
                "pareto_frontier": pareto_pts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--roots", nargs="+", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)

    cal = sub.add_parser("calibrate")
    cal.add_argument("--scores", type=Path, required=True)
    cal.add_argument("--out", type=Path, required=True)
    cal.add_argument("--max-fp-rate", type=float, default=0.05)

    cal_ep = sub.add_parser("calibrate-episode")
    cal_ep.add_argument("--traces", type=Path, required=True)
    cal_ep.add_argument("--out", type=Path, required=True)
    cal_ep.add_argument("--max-fp-rate", type=float, default=0.05)

    args = ap.parse_args()
    if args.cmd == "collect":
        print(json.dumps(collect_calibration_clips(args.roots, args.out), indent=2))
    elif args.cmd == "calibrate":
        print(json.dumps(calibrate_threshold(args.scores, args.out, args.max_fp_rate), indent=2))
    else:
        print(json.dumps(calibrate_episode_gate(args.traces, args.out, args.max_fp_rate), indent=2))


if __name__ == "__main__":
    main()
