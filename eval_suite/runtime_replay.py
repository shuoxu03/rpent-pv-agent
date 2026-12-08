#!/usr/bin/env python3
"""Runtime Tracer, Teaching Episode Exporter, and Latency/Token/Cost Profiler (JD #6).

Parses any RPent / Direct / Fixed evaluation directory into:
  - `teaching_episodes.jsonl`: auditable observation, skill call, receipt, failure diagnosis, and recovery records
  - `metrics_summary.json`: overall SR, per-suite SR, Goal-suite SR, Recovery SR, Early-Stop rate,
    Human-Takeover rate, latency p50/p90, token consumption, and equivalent API cost estimate.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skill_api.protocol import TeachingEpisodeRecord  # noqa: E402

_PATH_RE = re.compile(r"/(?P<suite>libero_[a-z0-9_]+)/task_(?P<task>\d+)/seed_(?P<seed>\d+)")


def parse_run_directory(
    run_dir: Path,
    variant_name: str,
    allowed_keys: set[tuple[str, int, int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # Case 1: Direct / Fixed baseline (`summary.json` or `result.json`)
    if (run_dir / "summary.json").exists() and not list(run_dir.rglob("transcript_*.json")):
        s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        for ep in s.get("episodes", []):
            if not ep.get("valid", True):
                continue
            rec = TeachingEpisodeRecord(
                episode_id=f"{variant_name}:{ep['suite']}:t{ep['task']}:s{ep['seed']}",
                suite=ep["suite"],
                task_id=int(ep["task"]),
                seed=int(ep["seed"]),
                instruction="",
                policy_backend=str(s.get("policy_type", "pi05")),
                harness_variant=variant_name,
                solved=bool(ep["solved"]),
                recovered_after_failure=False,
                escalated_to_human=False,
                total_elapsed_s=float(ep.get("elapsed_s", 0.0)),
                total_turns=1,
                total_skill_calls=1,
                early_stop_count=0,
                input_tokens=0,
                output_tokens=0,
                max_progress=1.0 if ep["solved"] else 0.0,
            ).to_dict()
            records.append(rec)
    else:
        # Case 2: RPent Agent Harness runs (`transcript_*.json` + optional `pv_summary.json`)
        for tr_path in sorted(run_dir.rglob("transcript_*.json")):
            if ".stale_" in tr_path.as_posix():
                continue
            m = _PATH_RE.search(tr_path.as_posix())
            if not m:
                continue
            if allowed_keys is not None and (m["suite"], int(m["task"]), int(m["seed"])) not in allowed_keys:
                continue
            try:
                tr = json.loads(tr_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "solved" not in tr:
                continue
            ep_dir = tr_path.parent
            pv: dict[str, Any] = {}
            if (ep_dir / "pv_summary.json").exists():
                try:
                    pv = json.loads((ep_dir / "pv_summary.json").read_text(encoding="utf-8"))
                except Exception:
                    pass
            stats = tr.get("stats") or {}
            turns_used = int(stats.get("turns_used") or 0)
            in_tokens = int(stats.get("total_input_tokens") or 0)
            out_tokens = int(stats.get("total_output_tokens") or 0)
            # Fallback: on planner timeouts, RPent leaves transcript.stats empty while run.log logs exact [usage]
            if (turns_used == 0 or in_tokens == 0) and (ep_dir / "run.log").exists():
                try:
                    log_txt = (ep_dir / "run.log").read_text(encoding="utf-8", errors="ignore")
                    matches = re.findall(r"\[usage\]\s+in=(\d+)\s+out=(\d+).*?requests=(\d+)", log_txt)
                    if matches:
                        last_in, last_out, last_req = matches[-1]
                        in_tokens = max(in_tokens, int(last_in))
                        out_tokens = max(out_tokens, int(last_out))
                        turns_used = max(turns_used, int(last_req))
                except Exception:
                    pass
            rec = TeachingEpisodeRecord(
                episode_id=f"{variant_name}:{m['suite']}:t{int(m['task'])}:s{int(m['seed'])}",
                suite=m["suite"],
                task_id=int(m["task"]),
                seed=int(m["seed"]),
                instruction=str(tr.get("task_description", "")),
                policy_backend=str(pv.get("skill_policy", "pi05")),
                harness_variant=variant_name,
                solved=bool(tr.get("solved", False)),
                recovered_after_failure=bool(pv.get("recovered_after_failure", False)),
                escalated_to_human=bool(pv.get("escalated_human", False)),
                total_elapsed_s=float(tr.get("elapsed_s") or 0.0),
                total_turns=turns_used,
                total_skill_calls=int(pv.get("n_skill_calls") or stats.get("tool_calls") or 0),
                early_stop_count=int(pv.get("early_stop_count") or 0),
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                max_progress=float(pv.get("max_progress", 1.0 if tr.get("solved") else 0.0)),
                failure_codes_seen=list(pv.get("failure_codes_seen") or []),
                steps=list(pv.get("receipts") or []),
            ).to_dict()
            records.append(rec)

    summary = summarize_records(records, variant_name)
    return records, summary


def summarize_records(records: list[dict[str, Any]], variant_name: str) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"variant": variant_name, "episodes": 0, "success_rate": 0.0}

    solved_recs = [r for r in records if r["solved"]]
    failed_recs = [r for r in records if not r["solved"]]
    solved = len(solved_recs)
    goal_recs = [r for r in records if "goal" in r["suite"]]
    goal_sr = sum(1 for r in goal_recs if r["solved"]) / max(1, len(goal_recs))
    long_recs = [r for r in records if "libero_10" in r["suite"]]
    long_sr = sum(1 for r in long_recs if r["solved"]) / max(1, len(long_recs))

    had_fail = [r for r in records if r.get("failure_codes_seen")]
    recovered = sum(1 for r in had_fail if r["solved"] or r["recovered_after_failure"])
    recovery_sr = recovered / max(1, len(had_fail))

    latencies = [float(r["total_elapsed_s"]) for r in records]
    total_elapsed = sum(latencies)
    solved_mean_lat = statistics.mean(float(r["total_elapsed_s"]) for r in solved_recs) if solved_recs else 0.0
    failed_mean_lat = statistics.mean(float(r["total_elapsed_s"]) for r in failed_recs) if failed_recs else 0.0
    time_per_success_s = (total_elapsed / solved) if solved > 0 else float("inf")

    turns = [int(r["total_turns"]) for r in records]
    in_tok = sum(int(r["input_tokens"]) for r in records)
    out_tok = sum(int(r["output_tokens"]) for r in records)
    # Reference API cost equivalent if run on frontier API (\$3/1M input, \$15/1M output) vs local \$0
    equiv_api_usd = (in_tok / 1e6) * 3.0 + (out_tok / 1e6) * 15.0
    equiv_api_usd_per_success = (equiv_api_usd / solved) if solved > 0 else float("inf")
    tokens_per_success = ((in_tok + out_tok) / solved) if solved > 0 else 0.0

    by_suite: dict[str, dict[str, Any]] = {}
    grouped = collections.defaultdict(list)
    for r in records:
        grouped[r["suite"]].append(r)
    for suite, items in sorted(grouped.items()):
        s_cnt = sum(1 for x in items if x["solved"])
        s_tot_lat = sum(float(x["total_elapsed_s"]) for x in items)
        by_suite[suite] = {
            "episodes": len(items),
            "solved": s_cnt,
            "sr": round(s_cnt / len(items), 4),
            "mean_elapsed_s": round(s_tot_lat / len(items), 2),
            "time_per_success_s": round(s_tot_lat / s_cnt, 2) if s_cnt > 0 else None,
        }

    failure_hist = collections.Counter(
        fc for r in records for fc in (r.get("failure_codes_seen") or [])
    )

    sorted_lat = sorted(latencies)
    p50 = sorted_lat[len(sorted_lat) // 2]
    p90 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.9))]
    es_eps = sum(1 for r in records if int(r.get("early_stop_count", 0)) > 0)

    return {
        "variant": variant_name,
        "episodes": n,
        "solved": solved,
        "success_rate": round(solved / n, 4),
        "goal_suite_sr": round(goal_sr, 4) if goal_recs else None,
        "long_suite_sr": round(long_sr, 4) if long_recs else None,
        "episodes_with_failure": len(had_fail),
        "recovery_sr": round(recovery_sr, 4) if had_fail else 0.0,
        "early_stop_total": sum(int(r["early_stop_count"]) for r in records),
        "early_stop_episode_rate": round(es_eps / n, 4),
        "escalated_human_rate": round(sum(1 for r in records if r["escalated_to_human"]) / n, 4),
        "mean_turns": round(statistics.mean(turns), 2),
        "total_elapsed_s": round(total_elapsed, 2),
        "mean_elapsed_s": round(statistics.mean(latencies), 2),
        "p50_elapsed_s": round(p50, 2),
        "p90_elapsed_s": round(p90, 2),
        "solved_mean_elapsed_s": round(solved_mean_lat, 2),
        "failed_mean_elapsed_s": round(failed_mean_lat, 2),
        "time_per_success_s": round(time_per_success_s, 2) if solved > 0 else None,
        "mean_input_tokens": round(in_tok / n, 1),
        "mean_output_tokens": round(out_tok / n, 1),
        "tokens_per_success": round(tokens_per_success, 1),
        "equiv_frontier_api_usd_per_100ep": round(equiv_api_usd / n * 100.0, 2),
        "equiv_frontier_api_usd_per_success": round(equiv_api_usd_per_success, 4) if solved > 0 else None,
        "failure_taxonomy": dict(failure_hist),
        "by_suite": by_suite,
    }


def _exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b=B wins, c=A wins)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) under Binomial(n, 0.5)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(float(min(1.0, 2.0 * p_one)), 6)


def _paired_permutation_pvalue(diffs: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    """Exact-distribution-free two-sided paired sign-flip permutation p-value."""
    if diffs.size == 0 or float(np.max(np.abs(diffs))) == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(float(np.mean(diffs)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, diffs.size))
    perm_means = np.abs(np.mean(signs * diffs[None, :], axis=1))
    p = (int(np.sum(perm_means >= obs - 1e-12)) + 1) / (n_perm + 1)
    return round(float(p), 6)


def compute_paired_statistics(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    label_a: str = "A",
    label_b: str = "B",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute strictly paired statistical tests & bootstrap 95% CIs comparing B vs A."""
    map_a = {(r["suite"], int(r["task_id"]), int(r["seed"])): r for r in records_a}
    map_b = {(r["suite"], int(r["task_id"]), int(r["seed"])): r for r in records_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return {"pair": f"{label_b}_vs_{label_a}", "n_paired": 0}

    sa = np.array([1.0 if map_a[k]["solved"] else 0.0 for k in common], dtype=np.float64)
    sb = np.array([1.0 if map_b[k]["solved"] else 0.0 for k in common], dtype=np.float64)
    ta = np.array([float(map_a[k]["total_elapsed_s"]) for k in common], dtype=np.float64)
    tb = np.array([float(map_b[k]["total_elapsed_s"]) for k in common], dtype=np.float64)

    # Discordant pairs for McNemar
    b_only = int(np.sum((sb == 1.0) & (sa == 0.0)))
    a_only = int(np.sum((sa == 1.0) & (sb == 0.0)))
    both_ok = int(np.sum((sa == 1.0) & (sb == 1.0)))
    both_fail = int(np.sum((sa == 0.0) & (sb == 0.0)))
    mcnemar_p = _exact_mcnemar_pvalue(b_only, a_only)

    time_diffs = tb - ta
    time_perm_p = _paired_permutation_pvalue(time_diffs, n_perm=n_boot, seed=seed)

    # Both-failed paired latency difference (isolates early-stop savings on hopeless episodes)
    bf_mask = (sa == 0.0) & (sb == 0.0)
    bf_diffs = (tb - ta)[bf_mask]
    bf_perm_p = _paired_permutation_pvalue(bf_diffs, n_perm=n_boot, seed=seed + 1) if bf_diffs.size > 0 else 1.0

    # Paired bootstrap 95% CIs
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    boot_dsr = np.mean(sb[idx] - sa[idx], axis=1)
    boot_dt = np.mean(tb[idx] - ta[idx], axis=1)
    boot_dt_pct = (np.sum(tb[idx], axis=1) - np.sum(ta[idx], axis=1)) / np.maximum(1e-9, np.sum(ta[idx], axis=1)) * 100.0

    # TPS bootstrap ratio (filter samples with >=1 solve in both)
    sum_sa = np.sum(sa[idx], axis=1)
    sum_sb = np.sum(sb[idx], axis=1)
    valid_tps = (sum_sa > 0) & (sum_sb > 0)
    if np.any(valid_tps):
        tps_a_b = np.sum(ta[idx][valid_tps], axis=1) / sum_sa[valid_tps]
        tps_b_b = np.sum(tb[idx][valid_tps], axis=1) / sum_sb[valid_tps]
        boot_dtps_pct = (tps_b_b - tps_a_b) / np.maximum(1e-9, tps_a_b) * 100.0
        tps_ci = [round(float(np.percentile(boot_dtps_pct, 2.5)), 2), round(float(np.percentile(boot_dtps_pct, 97.5)), 2)]
    else:
        tps_ci = None

    obs_tps_a = float(np.sum(ta) / np.sum(sa)) if np.sum(sa) > 0 else None
    obs_tps_b = float(np.sum(tb) / np.sum(sb)) if np.sum(sb) > 0 else None
    obs_dtps_pct = (
        round((obs_tps_b - obs_tps_a) / obs_tps_a * 100.0, 2)
        if (obs_tps_a is not None and obs_tps_b is not None and obs_tps_a > 0)
        else None
    )

    return {
        "pair": f"{label_b}_vs_{label_a}",
        "label_a": label_a,
        "label_b": label_b,
        "n_paired": len(common),
        "sr_a": round(float(np.mean(sa)), 4),
        "sr_b": round(float(np.mean(sb)), 4),
        "delta_sr_pp": round(float(np.mean(sb - sa) * 100.0), 2),
        "delta_sr_pp_ci95": [round(float(np.percentile(boot_dsr, 2.5) * 100.0), 2), round(float(np.percentile(boot_dsr, 97.5) * 100.0), 2)],
        "discordant": {"both_ok": both_ok, "both_fail": both_fail, "b_only_wins": b_only, "a_only_wins": a_only},
        "mcnemar_exact_p": mcnemar_p,
        "mean_time_a_s": round(float(np.mean(ta)), 2),
        "mean_time_b_s": round(float(np.mean(tb)), 2),
        "delta_time_s": round(float(np.mean(time_diffs)), 2),
        "delta_time_s_ci95": [round(float(np.percentile(boot_dt, 2.5)), 2), round(float(np.percentile(boot_dt, 97.5)), 2)],
        "delta_time_pct": round(float((np.mean(tb) - np.mean(ta)) / max(1e-9, np.mean(ta)) * 100.0), 2),
        "delta_time_pct_ci95": [round(float(np.percentile(boot_dt_pct, 2.5)), 2), round(float(np.percentile(boot_dt_pct, 97.5)), 2)],
        "time_paired_perm_p": time_perm_p,
        "both_failed_n": int(bf_diffs.size),
        "both_failed_delta_s": round(float(np.mean(bf_diffs)), 2) if bf_diffs.size > 0 else None,
        "both_failed_delta_pct": round(float(np.mean(bf_diffs) / max(1e-9, float(np.mean(ta[bf_mask]))) * 100.0), 2) if bf_diffs.size > 0 else None,
        "both_failed_perm_p": bf_perm_p,
        "tps_a_s": round(obs_tps_a, 2) if obs_tps_a is not None else None,
        "tps_b_s": round(obs_tps_b, 2) if obs_tps_b is not None else None,
        "delta_tps_pct": obs_dtps_pct,
        "delta_tps_pct_ci95": tps_ci,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--variant", default="run")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None, help="Optional eval_manifest_hard4.json to filter strictly paired episodes")
    ap.add_argument("--compare-jsonl", nargs="+", type=Path, default=None, help="Teaching episode JSONLs [A, B, ...] to compute paired statistics")
    ap.add_argument("--stats-out", type=Path, default=None)
    args = ap.parse_args()

    if args.compare_jsonl:
        loaded = []
        for fp in args.compare_jsonl:
            recs = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
            lbl = recs[0]["harness_variant"] if recs else fp.stem
            loaded.append((lbl, recs))
        comparisons = []
        for i in range(len(loaded)):
            for j in range(i + 1, len(loaded)):
                comparisons.append(compute_paired_statistics(loaded[i][1], loaded[j][1], loaded[i][0], loaded[j][0]))
        out = {"comparisons": comparisons}
        if args.stats_out:
            args.stats_out.parent.mkdir(parents=True, exist_ok=True)
            args.stats_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return

    assert args.run_dir is not None and args.out_dir is not None, "--run-dir and --out-dir required"
    allowed: set[tuple[str, int, int]] | None = None
    if args.manifest is not None and args.manifest.exists():
        mf = json.loads(args.manifest.read_text(encoding="utf-8"))
        allowed = {(e["suite"], int(e["task"]), int(e["seed"])) for e in mf.get("episodes", [])}

    records, summary = parse_run_directory(args.run_dir, args.variant, allowed_keys=allowed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    te_path = args.out_dir / f"{args.variant}_teaching_episodes.jsonl"
    with te_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sum_path = args.out_dir / f"{args.variant}_metrics.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_suite"}, indent=2))


if __name__ == "__main__":
    main()
