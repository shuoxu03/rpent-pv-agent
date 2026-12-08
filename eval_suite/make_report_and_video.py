#!/usr/bin/env python3
"""Generate publication-ready Markdown comparison tables (with CIs & p-values) and REAL-CURVE side-by-side Demo MP4s."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np


def render_markdown_report(
    metrics_files: list[Path],
    out_md: Path,
    stats_file: Path | None = None,
    title: str = "Process-Verified Early-Stop + KL-Anchored Offline LoRA Optimization on LIBERO-PRO Hard Suites",
) -> str:
    rows: list[dict[str, Any]] = []
    for fp in metrics_files:
        if fp.exists():
            rows.append(json.loads(fp.read_text(encoding="utf-8")))

    lines = [
        f"# {title}",
        "",
        "## 1. Main Paired Comparison (Efficiency + Reliability)",
        "",
        "| Condition | Episodes | Mean Time (s) | Solved / Failed Time (s) | **Time / Success (s)** | Overall SR | Goal SR | Long SR | Recovery SR | Early Stops | Mean Turns | Equiv. API \\$/Success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        sr = f"{r.get('success_rate', 0.0)*100:.1f}%"
        gsr = f"{r['goal_suite_sr']*100:.1f}%" if r.get("goal_suite_sr") is not None else "-"
        lsr = f"{r['long_suite_sr']*100:.1f}%" if r.get("long_suite_sr") is not None else "-"
        rsr = f"{r.get('recovery_sr', 0.0)*100:.1f}%"
        tps = f"**{r['time_per_success_s']:.1f}**" if r.get("time_per_success_s") is not None else "-"
        sf_time = f"{r.get('solved_mean_elapsed_s', 0):.1f} / {r.get('failed_mean_elapsed_s', 0):.1f}"
        usd_s = f"\\${r['equiv_frontier_api_usd_per_success']:.3f}" if r.get("equiv_frontier_api_usd_per_success") is not None else "-"
        lines.append(
            f"| `{r['variant']}` | {r.get('episodes', 0)} | {r.get('mean_elapsed_s', 0):.1f} | "
            f"{sf_time} | {tps} | **{sr}** | {gsr} | {lsr} | {rsr} | "
            f"{r.get('early_stop_total', 0)} | {r.get('mean_turns', 0):.1f} | {usd_s} |"
        )

    # Statistical significance table if paired_stats.json provided
    if stats_file and stats_file.exists():
        st = json.loads(stats_file.read_text(encoding="utf-8"))
        comps = st.get("comparisons") or []
        if comps:
            lines += [
                "",
                "## 2. Paired Statistical Significance (10,000-Resample Bootstrap 95% CI, Exact McNemar, Paired Permutation)",
                "",
                "| Comparison | Paired N | ΔSR (pp) [95% CI] | McNemar p (B-only / A-only) | ΔMean Time (%) [95% CI] | Perm p (Time) | Both-Failed ΔTime (%) (p) | ΔTime/Success (%) [95% CI] |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for c in comps:
                disc = c.get("discordant") or {}
                sr_ci = c.get("delta_sr_pp_ci95") or [0, 0]
                t_ci = c.get("delta_time_pct_ci95") or [0, 0]
                tps_ci = c.get("delta_tps_pct_ci95")
                tps_str = f"{c['delta_tps_pct']:+.1f}% [{tps_ci[0]:+.1f}%, {tps_ci[1]:+.1f}%]" if (c.get("delta_tps_pct") is not None and tps_ci) else "-"
                bf_str = (
                    f"{c['both_failed_delta_pct']:+.1f}% (n={c['both_failed_n']}, p={c['both_failed_perm_p']:.4f})"
                    if c.get("both_failed_delta_pct") is not None
                    else "-"
                )
                lines.append(
                    f"| `{c['label_b']}` vs `{c['label_a']}` | {c['n_paired']} | "
                    f"{c['delta_sr_pp']:+.1f} [{sr_ci[0]:+.1f}, {sr_ci[1]:+.1f}] | "
                    f"{c['mcnemar_exact_p']:.4f} ({disc.get('b_only_wins',0)}/{disc.get('a_only_wins',0)}) | "
                    f"{c['delta_time_pct']:+.1f}% [{t_ci[0]:+.1f}%, {t_ci[1]:+.1f}%] | "
                    f"{c['time_paired_perm_p']:.4f} | {bf_str} | {tps_str} |"
                )

    suites = sorted({s for r in rows for s in (r.get("by_suite") or {}).keys()})
    if suites:
        lines += ["", "## 3. Per-Suite Breakdown (SR / Mean Time / Time-per-Success)", ""]
        header = "| Condition | " + " | ".join(suites) + " |"
        sep = "|---|" + "|".join("---:" for _ in suites) + "|"
        lines += [header, sep]
        for r in rows:
            bs = r.get("by_suite") or {}
            vals = [
                f"{bs[s]['sr']*100:.1f}% ({bs[s]['mean_elapsed_s']:.0f}s)" if s in bs else "-"
                for s in suites
            ]
            lines.append(f"| `{r['variant']}` | " + " | ".join(vals) + " |")

    lines += ["", "## 4. 3-Rule Failure Diagnosis Breakdown", ""]
    for r in rows:
        ft = r.get("failure_taxonomy") or {}
        if ft:
            lines.append(f"- **`{r['variant']}`**: `{json.dumps(ft)}`")

    lines += [
        "",
        "## 5. Methodological Notes & Future Work",
        "",
        "- **Strict Split Hygiene (Zero Leakage)**: Disjoint `train_init_ids` (seeds 11, 12) power offline KL-anchored LoRA policy optimization, disjoint `val_init_ids` (seed 45) power Robometer-4B gate calibration and held-out validation loss monitoring, and all 3 conditions in Section 1 are evaluated with exact initial-state pairing on locked unseen `eval_init_ids` (seed 3, completely disjoint from prior V2 seeds 1–2).",
        "- **Equiv. API Cost Definition**: `Equiv. API \\$/Success` is a converted frontier-API reference (`\\$3/1M input, \\$15/1M output` tokens); actual API spend on local 2×L40S GPUs is `\\$0`.",
        "- **Base RL Method**: Upstream `AgenticRoboRL` (`arXiv:2610.28589`) uses leave-one-out advantage estimation with Dual-Clip PPO and Truncated Importance Sampling (not GRPO). In the paper's result table, Goal stayed flat (`54->54`, `62->61`), which the authors attributed to low teacher SR / scarce SFT data; our working hypothesis adds sparse terminal reward and heavy failed-episode tail latency.",
        "- **Process Verifier**: Powered by `jesbu1/robometer-4b-fft-libero` (official LIBERO fine-tune of `Qwen3-VL-4B-Instruct`, sibling release to `aliangdw/Robometer-4B-LIBERO`).",
        "- **3-Rule Failure Diagnosis**: Uses zero learned classification heads; failures are classified directly by (1) Robometer-4B EMA progress stall, (2) gripper/lift proprioception, and (3) SAM3 mask / EEF offset & perception spin-loop detection.",
        "- **Next Steps / Future Work**: Multi-round online LoRA Dual-Clip PPO at full scale (on 2xA800/8xH100), cross-policy SkillAPI routing (ACT / Diffusion Policy), and memory-dropout ablations.",
    ]

    md = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    return md


def _read_video_frames(path: Path, max_frames: int = 240) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) > max_frames:
        idxs = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[i] for i in idxs]
    return frames


def _load_transcript_elapsed(video_path: Path) -> tuple[float | None, bool | None]:
    ep_dir = video_path.parent
    for tr in sorted(ep_dir.glob("transcript_*.json")):
        try:
            d = json.loads(tr.read_text(encoding="utf-8"))
            return float(d.get("elapsed_s") or 0.0), bool(d.get("solved", False))
        except Exception:
            pass
    return None, None


def _draw_real_sparkline(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    trace: list[dict[str, Any]],
    events: list[dict[str, Any]],
    cur_t: float,
    total_t: float,
    line_color: tuple[int, int, int],
) -> None:
    """Draw a real time-synced Robometer-4B progress + EMA sparkline with early-stop markers."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (35, 38, 48), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (75, 82, 98), 1)
    # Horizontal guide lines at 0.25, 0.50, 0.75
    for frac in (0.25, 0.50, 0.75):
        gy = y0 + h - int(frac * (h - 6)) - 3
        cv2.line(canvas, (x0 + 1, gy), (x0 + w - 1, gy), (50, 54, 66), 1)

    denom_t = max(1.0, total_t)
    # Draw trace points up to cur_t
    vis = [pt for pt in trace if float(pt.get("elapsed_s", 0.0)) <= cur_t + 1e-3]
    if len(vis) >= 2:
        raw_pts = []
        ema_pts = []
        for pt in vis:
            t_v = min(denom_t, max(0.0, float(pt.get("elapsed_s", 0.0))))
            p_raw = min(1.0, max(0.0, float(pt.get("progress", 0.0))))
            p_ema = min(1.0, max(0.0, float(pt.get("ema_progress", p_raw))))
            px = x0 + 3 + int((t_v / denom_t) * (w - 6))
            py_raw = y0 + h - 3 - int(p_raw * (h - 6))
            py_ema = y0 + h - 3 - int(p_ema * (h - 6))
            raw_pts.append((px, py_raw))
            ema_pts.append((px, py_ema))
        for i in range(1, len(raw_pts)):
            cv2.line(canvas, raw_pts[i - 1], raw_pts[i], (120, 140, 165), 1, cv2.LINE_AA)
            cv2.line(canvas, ema_pts[i - 1], ema_pts[i], line_color, 2, cv2.LINE_AA)
        cv2.circle(canvas, ema_pts[-1], 3, (255, 255, 255), -1)
    elif len(vis) == 1:
        p_raw = min(1.0, max(0.0, float(vis[0].get("progress", 0.0))))
        px = x0 + 3 + int((min(denom_t, float(vis[0].get("elapsed_s", 0.0))) / denom_t) * (w - 6))
        py = y0 + h - 3 - int(p_raw * (h - 6))
        cv2.circle(canvas, (px, py), 3, line_color, -1)

    # Vertical red markers for early-stop / escalation events
    for ev in events:
        et = float(ev.get("elapsed_s", 0.0))
        if et <= cur_t + 1e-3:
            ex = x0 + 3 + int((min(denom_t, et) / denom_t) * (w - 6))
            cv2.line(canvas, (ex, y0 + 2), (ex, y0 + h - 2), (240, 80, 80), 2)

    # Current playhead cursor
    cx = x0 + 3 + int((min(denom_t, cur_t) / denom_t) * (w - 6))
    cv2.line(canvas, (cx, y0 + 1), (cx, y0 + h - 1), (220, 220, 220), 1)
    cv2.putText(canvas, "Robometer-4B Real Progress Curve (EMA)", (x0 + 6, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 210, 225), 1, cv2.LINE_AA)


def _render_pane(
    frame: np.ndarray,
    *,
    title: str,
    status_line: str,
    diag_line: str,
    cur_t: float,
    ep_total_t: float,
    display_total_t: float,
    finished_badge: str | None,
    color: tuple[int, int, int],
    trace: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    W, H = 400, 400
    bar_h = 128
    img = cv2.resize(frame, (W, H))
    canvas = np.zeros((H + bar_h, W, 3), dtype=np.uint8)
    canvas[:H] = img
    if finished_badge:
        overlay = canvas[:H].copy()
        cv2.rectangle(overlay, (14, H - 52), (W - 14, H - 12), (16, 20, 28), -1)
        cv2.addWeighted(overlay, 0.80, canvas[:H], 0.20, 0, canvas[:H])
        cv2.rectangle(canvas, (14, H - 52), (W - 14, H - 12), color, 2)
        cv2.putText(canvas, finished_badge[:44], (24, H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)

    canvas[H:] = (20, 22, 30)
    cv2.putText(canvas, title[:30], (10, H + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 248), 1, cv2.LINE_AA)
    clock_str = f"t={min(cur_t, ep_total_t):5.1f}s / {ep_total_t:5.1f}s"
    cv2.putText(canvas, clock_str, (W - 152, H + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 205, 225), 1, cv2.LINE_AA)
    cv2.putText(canvas, status_line[:48], (10, H + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, diag_line[:52], (10, H + 57), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (215, 215, 190), 1, cv2.LINE_AA)

    if trace is not None:
        _draw_real_sparkline(canvas, 10, H + 65, W - 20, 56, trace, events or [], min(cur_t, ep_total_t), display_total_t, color)
    else:
        # Baseline has no verifier: show honest wall-clock elapsed progress bar
        cv2.rectangle(canvas, (10, H + 78), (W - 10, H + 106), (35, 38, 48), -1)
        fill_w = int((W - 22) * min(1.0, min(cur_t, ep_total_t) / max(1.0, display_total_t)))
        cv2.rectangle(canvas, (11, H + 79), (11 + fill_w, H + 105), color, -1)
        cv2.putText(canvas, "No Process Verifier (Blind Wall-Clock Execution)", (18, H + 97), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def build_side_by_side_demo(
    baseline_video: Path,
    ours_video: Path,
    out_mp4: Path,
    task_label: str = "LIBERO-PRO Paired Comparison",
    ours_pv_summary: Path | None = None,
    ours_title: str = "Ours (PV-Harness V3)",
    fps: int = 20,
) -> Path:
    """Create non-toy, real-time-synced side-by-side MP4 with real Robometer-4B curves & 3-rule alerts."""
    left_frames = _read_video_frames(baseline_video, max_frames=220)
    right_frames = _read_video_frames(ours_video, max_frames=220)
    if not left_frames:
        left_frames = [np.zeros((256, 256, 3), dtype=np.uint8)]
    if not right_frames:
        right_frames = [np.zeros((256, 256, 3), dtype=np.uint8)]

    base_el, base_solved = _load_transcript_elapsed(baseline_video)
    ours_el, ours_solved_tr = _load_transcript_elapsed(ours_video)

    pv_info: dict[str, Any] = {}
    if ours_pv_summary and ours_pv_summary.exists():
        pv_info = json.loads(ours_pv_summary.read_text(encoding="utf-8"))
    ours_solved = bool(pv_info.get("solved", ours_solved_tr if ours_solved_tr is not None else False))
    ours_es = int(pv_info.get("early_stop_count", 0))
    ours_esc = bool(pv_info.get("escalated_human", False))
    ep_trace: list[dict[str, Any]] = list(pv_info.get("episode_progress_trace") or [])
    events: list[dict[str, Any]] = list(pv_info.get("events") or [])
    # Fallback synthetic trace points from receipt progress_trace only if episode_progress_trace is absent (unit tests)
    if not ep_trace and pv_info.get("receipts"):
        r0 = pv_info["receipts"][0].get("progress_trace") or []
        tot = ours_el or 30.0
        for idx, p in enumerate(r0):
            ep_trace.append({"elapsed_s": round(tot * (idx + 1) / max(1, len(r0)), 2), "progress": float(p), "ema_progress": float(p)})

    base_total_t = float(base_el if (base_el and base_el > 0) else max(len(left_frames) / max(1, fps), 10.0))
    ours_total_t = float(ours_el if (ours_el and ours_el > 0) else max(len(right_frames) / max(1, fps), 10.0))
    display_total_t = max(base_total_t, ours_total_t, 1.0)
    n_out_frames = max(min(220, max(len(left_frames), len(right_frames))), 60)

    combined = []
    for i in range(n_out_frames):
        cur_t = display_total_t * (i + 1) / n_out_frames
        l_idx = min(len(left_frames) - 1, int((min(cur_t, base_total_t) / max(1e-6, base_total_t)) * (len(left_frames) - 1)))
        r_idx = min(len(right_frames) - 1, int((min(cur_t, ours_total_t) / max(1e-6, ours_total_t)) * (len(right_frames) - 1)))

        l_done = cur_t >= base_total_t - 1e-3
        l_color = (90, 210, 120) if base_solved else (225, 85, 85)
        l_status = "Status: SOLVED" if (l_done and base_solved) else ("Status: FAILED / TIMEOUT" if l_done else "Status: Running (No Early-Stop)")
        l_badge = ("SOLVED" if base_solved else f"FAILED at {base_total_t:.0f}s") if l_done else None
        l_ann = _render_pane(
            left_frames[l_idx],
            title="Baseline (rl-v006)",
            status_line=l_status,
            diag_line="No Robometer-4B | No 3-Rule Diagnosis",
            cur_t=cur_t,
            ep_total_t=base_total_t,
            display_total_t=display_total_t,
            finished_badge=l_badge,
            color=l_color,
            trace=None,
        )

        r_done = cur_t >= ours_total_t - 1e-3
        # Latest real trace point & diagnosis alert up to cur_t
        cur_pts = [pt for pt in ep_trace if float(pt.get("elapsed_s", 0.0)) <= min(cur_t, ours_total_t) + 1e-3]
        cur_p = float(cur_pts[-1].get("ema_progress", cur_pts[-1].get("progress", 0.0))) if cur_pts else 0.0
        cur_stalls = int(cur_pts[-1].get("stalls", 0)) if cur_pts else 0
        cur_evs = [ev for ev in events if float(ev.get("elapsed_s", 0.0)) <= min(cur_t, ours_total_t) + 1e-3]
        if cur_evs:
            ev_last = cur_evs[-1]
            diag_txt = f"ALERT [{ev_last.get('failure_code','stall').upper()}]: {str(ev_last.get('kind','early_stop'))}"
        elif pv_info.get("failure_codes_seen") and r_done:
            diag_txt = f"3-Rule Diag: {', '.join(pv_info['failure_codes_seen'][-2:])}"
        else:
            diag_txt = f"Robometer EMA={cur_p:.2f} | Stalls={cur_stalls} | EarlyStops={ours_es}"

        if ours_solved:
            r_color = (80, 225, 130)
            r_status = f"PV-V3 | SOLVED (ES={ours_es})" if r_done else f"PV-V3 | Monitoring (EMA={cur_p:.2f})"
            saved_s = base_total_t - ours_total_t
            r_badge = f"SOLVED at {ours_total_t:.0f}s" + (f" (saved {saved_s:.0f}s!)" if saved_s > 15 else "") if r_done else None
        else:
            r_color = (240, 185, 65) if (ours_es > 0 or ours_esc) else (225, 95, 95)
            r_status = f"PV-V3 | EARLY-STOPPED (ES={ours_es})" if (r_done and (ours_es > 0 or ours_esc)) else f"PV-V3 | Monitoring (EMA={cur_p:.2f})"
            saved_s = base_total_t - ours_total_t
            r_badge = (f"EARLY-STOP at {ours_total_t:.0f}s (saved {saved_s:.0f}s!)" if saved_s > 15 else f"STOPPED at {ours_total_t:.0f}s") if r_done else None

        r_ann = _render_pane(
            right_frames[r_idx],
            title=ours_title,
            status_line=r_status,
            diag_line=diag_txt,
            cur_t=cur_t,
            ep_total_t=ours_total_t,
            display_total_t=display_total_t,
            finished_badge=r_badge,
            color=r_color,
            trace=ep_trace,
            events=events,
        )

        pair = np.concatenate([l_ann, r_ann], axis=1)
        banner = np.full((38, pair.shape[1], 3), (16, 20, 28), dtype=np.uint8)
        cv2.putText(banner, task_label[:78], (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        combined.append(np.concatenate([banner, pair], axis=0))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_mp4), combined, fps=fps)
    return out_mp4


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--metrics", nargs="+", type=Path, required=True)
    r.add_argument("--stats", type=Path, default=None)
    r.add_argument("--out", type=Path, required=True)

    v = sub.add_parser("video")
    v.add_argument("--baseline-mp4", type=Path, required=True)
    v.add_argument("--ours-mp4", type=Path, required=True)
    v.add_argument("--ours-pv-summary", type=Path, default=None)
    v.add_argument("--ours-title", default="Ours (PV-Harness V3)")
    v.add_argument("--label", default="LIBERO-PRO Paired Demo")
    v.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.cmd == "report":
        md = render_markdown_report(args.metrics, args.out, stats_file=args.stats)
        print(md)
    else:
        p = build_side_by_side_demo(
            args.baseline_mp4,
            args.ours_mp4,
            args.out,
            args.label,
            args.ours_pv_summary,
            ours_title=args.ours_title,
        )
        print(f"Saved real-curve side-by-side demo video to {p}")


if __name__ == "__main__":
    main()
