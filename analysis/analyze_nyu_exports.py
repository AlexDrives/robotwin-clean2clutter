"""Reproducible audit of NYU-exported long-horizon evaluations and training curves (data/nyu_exports/).

Verifies SHA256SUMS.txt, cross-checks against the 20-ep table, and computes:
  1. 80-episode prefix curve + 5,000-trial finite-pool without-replacement subsampling (N=1..80).
  2. 80-episode per-task 50-task breakdown + cap-5 / status_note sensitivity checks.
  3. Same-protocol paired comparison: 22k+8k vs +5k (50 ep) and +6k (20 ep), including
     same-protocol episode-index seed mismatch, 2x2 discordant flips, exact McNemar p,
     20,000-iter task-cluster bootstrap 95% CI, and N=1..50 prefix convergence curves.
  4. Early 10-task progression (main 30k -> main 40k -> 40k+10k), including seed-matched deltas.
  5. Training scalar summaries (wall-clock s/step, median steptime, total hours, loss/LR trajectories).

Outputs:
  data/nyu_verified_metrics.json
  data/nyu_metrics_summary.md
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PAPER_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PAPER_ROOT.parent
NYU_DIR = PAPER_ROOT / "data" / "nyu_exports"
OUT_JSON = PAPER_ROOT / "data" / "nyu_verified_metrics.json"
OUT_MD = PAPER_ROOT / "data" / "nyu_metrics_summary.md"

RNG_SEED = 20261208
N_SUBSAMPLE = 5000
N_BOOTSTRAP = 20000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_binomial_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    m = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def verify_sha256sums() -> dict[str, Any]:
    sums_path = NYU_DIR / "SHA256SUMS.txt"
    checked = {}
    mismatches = []
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        fname = fname.strip()
        fpath = NYU_DIR / fname
        actual = sha256_file(fpath)
        ok = actual == expected
        checked[fname] = {"expected": expected, "actual": actual, "ok": ok, "bytes": fpath.stat().st_size}
        if not ok:
            mismatches.append(fname)
    return {"files_checked": len(checked), "mismatches": mismatches, "details": checked}


def load_nyu_csv(fname: str) -> list[dict[str, Any]]:
    rows = []
    with (NYU_DIR / fname).open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "run_id": r["run_id"],
                "checkpoint_id": r["checkpoint_id"],
                "setting": r["setting"],
                "task": r["task"],
                "episode": int(r["episode"]),
                "seed": int(r["seed"]) if r["seed"] != "" else None,
                "success": int(r["success"]),
                "steps": int(r["steps"]) if r["steps"] != "" else None,
                "max_steps": int(r["max_steps"]) if r["max_steps"] != "" else None,
                "skipped_seeds": int(r["skipped_seeds"]) if r["skipped_seeds"] != "" else None,
                "expert_exhausted": int(r["expert_exhausted"]),
                "status_note": r["status_note"].strip(),
                "instruction_type": r["instruction_type"].strip(),
            })
    return rows


def crosscheck_first20(long_rows: list[dict[str, Any]]) -> dict[str, Any]:
    old_csv = WORKSPACE_ROOT / "artifacts" / "lingbot-competiton-fbfyfbf" / "prelim" / "results" / "s22k8k_20ep_episodes.csv"
    if not old_csv.exists():
        return {"skipped": True}
    old_map = {}
    with old_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["setting"], r["任务"], int(r["回合"]))
            old_map[key] = (int(r["种子"]), 1 if r["结果"] == "成功" else 0)
    mismatches = 0
    checked = 0
    for r in long_rows:
        if r["episode"] <= 20:
            key = (r["setting"], r["task"], r["episode"])
            checked += 1
            if old_map.get(key) != (r["seed"], r["success"]):
                mismatches += 1
    return {"checked_rows": checked, "mismatches": mismatches}


def analyze_80ep_pool(long_rows: list[dict[str, Any]], rng: np.random.Generator) -> dict[str, Any]:
    by_st: dict[str, dict[str, list[dict[str, Any]]]] = {
        "demo_clean": defaultdict(list),
        "demo_randomized": defaultdict(list),
    }
    for r in long_rows:
        by_st[r["setting"]][r["task"]].append(r)
    for s in by_st:
        for t in by_st[s]:
            by_st[s][t].sort(key=lambda x: x["episode"])

    tasks = sorted(by_st["demo_clean"].keys())
    assert len(tasks) == 50

    # Uniform 80-episode matrix (50, 80) per setting
    mat = {}
    for s in ("demo_clean", "demo_randomized"):
        arr = np.zeros((50, 80), dtype=np.int8)
        for ti, t in enumerate(tasks):
            eps = [r for r in by_st[s][t] if r["episode"] <= 80]
            assert len(eps) == 80, f"{s}/{t} has {len(eps)} eps <= 80"
            arr[ti, :] = [r["success"] for r in eps]
        mat[s] = arr

    # Key prefix milestones & segments
    milestones = {}
    for n in (7, 10, 20, 40, 50, 60, 80):
        c_suc = int(mat["demo_clean"][:, :n].sum())
        r_suc = int(mat["demo_randomized"][:, :n].sum())
        tot = 50 * n
        milestones[f"N{n}"] = {
            "N": n,
            "attempts_per_setting": tot,
            "clean_suc": c_suc,
            "clean_pct": round(100.0 * c_suc / tot, 4),
            "rand_suc": r_suc,
            "rand_pct": round(100.0 * r_suc / tot, 4),
            "mean_pct": round(50.0 * (c_suc + r_suc) / tot, 4),
        }

    segments = {}
    for name, a, b in [("ep_1_10", 0, 10), ("ep_11_20", 10, 20), ("ep_21_50", 20, 50), ("ep_51_80", 50, 80), ("ep_11_80", 10, 80)]:
        tot = 50 * (b - a)
        c_suc = int(mat["demo_clean"][:, a:b].sum())
        r_suc = int(mat["demo_randomized"][:, a:b].sum())
        segments[name] = {
            "attempts_per_setting": tot,
            "clean_suc": c_suc,
            "clean_pct": round(100.0 * c_suc / tot, 4),
            "rand_suc": r_suc,
            "rand_pct": round(100.0 * r_suc / tot, 4),
        }

    # Finite-pool without-replacement subsampling over the 80-ep pool (5,000 trials)
    # Generate 5,000 random permutations per task (50, 5000, 80) via argsort of uniform randoms -> exact without-replacement prefix sums!
    subsampling = {}
    for s in ("demo_clean", "demo_randomized"):
        arr = mat[s]  # (50, 80)
        # Compute per-trial cumulative success sums across all 50 tasks for N=1..80
        cum_totals = np.zeros((N_SUBSAMPLE, 80), dtype=np.int32)
        for ti in range(50):
            # Random permutation of 80 indices for each of 5,000 trials
            keys = rng.random((N_SUBSAMPLE, 80))
            order = np.argsort(keys, axis=1)
            perm_vals = arr[ti][order]  # (5000, 80)
            cum_totals += np.cumsum(perm_vals, axis=1)
        by_N = []
        for n in range(1, 81):
            tot = 50 * n
            obs_suc = int(arr[:, :n].sum())
            obs_pct = 100.0 * obs_suc / tot
            dist = 100.0 * cum_totals[:, n - 1] / tot
            lt = float(np.mean(dist < obs_pct)) * 100.0
            le = float(np.mean(dist <= obs_pct)) * 100.0
            ge_cnt = int(np.sum(dist >= obs_pct))
            by_N.append({
                "N": n,
                "obs_suc": obs_suc,
                "obs_pct": round(obs_pct, 4),
                "mean_pct": round(float(np.mean(dist)), 4),
                "std_pct": round(float(np.std(dist)), 4),
                "p2_5_pct": round(float(np.percentile(dist, 2.5)), 4),
                "p25_pct": round(float(np.percentile(dist, 25.0)), 4),
                "p50_pct": round(float(np.percentile(dist, 50.0)), 4),
                "p75_pct": round(float(np.percentile(dist, 75.0)), 4),
                "p97_5_pct": round(float(np.percentile(dist, 97.5)), 4),
                "emp_pct_mid": round(0.5 * (lt + le), 2),
                "draws_ge_obs": ge_cnt,
                "tail_prob_ge_obs": round(ge_cnt / N_SUBSAMPLE, 6),
            })
        subsampling[s] = {
            "N10": by_N[9],
            "N20": by_N[19],
            "N50": by_N[49],
            "by_N": by_N,
        }

    # Expert cap-5 & status_note stats over N<=80
    cap_stats = {}
    note_stats = {}
    for s in ("demo_clean", "demo_randomized"):
        sub_rows = [r for r in long_rows if r["setting"] == s and r["episode"] <= 80]
        skipped = sum(r["skipped_seeds"] or 0 for r in sub_rows)
        exh = [r for r in sub_rows if r["expert_exhausted"] == 1]
        no_scene = [r for r in sub_rows if "no_scene" in r["status_note"]]
        exh_eval = [r for r in exh if "no_scene" not in r["status_note"]]
        non_exh = [r for r in sub_rows if r["expert_exhausted"] == 0]
        dual = [r for r in sub_rows if "dual_worker" in r["status_note"]]
        backfill = [r for r in sub_rows if "backfilled" in r["status_note"]]
        cap_stats[s] = {
            "total_episodes": len(sub_rows),
            "skipped_seeds": skipped,
            "cap5_episodes": len(exh),
            "no_scene_failures": len(no_scene),
            "cap5_policy_eval_suc": sum(r["success"] for r in exh_eval),
            "cap5_policy_eval_tot": len(exh_eval),
            "cap5_policy_eval_pct": round(100.0 * sum(r["success"] for r in exh_eval) / len(exh_eval), 2) if exh_eval else None,
            "non_cap5_suc": sum(r["success"] for r in non_exh),
            "non_cap5_tot": len(non_exh),
            "non_cap5_pct": round(100.0 * sum(r["success"] for r in non_exh) / len(non_exh), 2),
        }
        note_stats[s] = {
            "dual_worker_rows": len(dual),
            "backfilled_rows": len(backfill),
            "no_scene_rows": len(no_scene),
            "exclude_dual_and_backfill_pct": round(
                100.0 * sum(r["success"] for r in sub_rows if "dual_worker" not in r["status_note"] and "backfilled" not in r["status_note"])
                / sum(1 for r in sub_rows if "dual_worker" not in r["status_note"] and "backfilled" not in r["status_note"]),
                4,
            ),
        }

    # Per-task 80-ep breakdown
    per_task = []
    for ti, t in enumerate(tasks):
        c_suc = int(mat["demo_clean"][ti].sum())
        r_suc = int(mat["demo_randomized"][ti].sum())
        c_pct = 100.0 * c_suc / 80.0
        r_pct = 100.0 * r_suc / 80.0
        per_task.append({
            "task": t,
            "clean_suc_80": c_suc,
            "clean_pct_80": round(c_pct, 2),
            "rand_suc_80": r_suc,
            "rand_pct_80": round(r_pct, 2),
            "gap_pp_80": round(c_pct - r_pct, 2),
        })
    per_task.sort(key=lambda x: (x["rand_pct_80"], x["clean_pct_80"], x["task"]))

    c_arr = np.array([x["clean_pct_80"] for x in per_task])
    r_arr = np.array([x["rand_pct_80"] for x in per_task])
    g_arr = np.array([x["gap_pp_80"] for x in per_task])
    dist_summary = {}
    for name, a in [("C2C", c_arr), ("C2R", r_arr), ("Gap", g_arr)]:
        q25, med, q75 = np.percentile(a, [25, 50, 75])
        dist_summary[name] = {
            "mean": round(float(np.mean(a)), 2),
            "sd": round(float(np.std(a, ddof=1)), 2),
            "min": round(float(np.min(a)), 2),
            "q25": round(float(q25), 2),
            "median": round(float(med), 2),
            "q75": round(float(q75), 2),
            "iqr": round(float(q75 - q25), 2),
            "max": round(float(np.max(a)), 2),
        }

    return {
        "milestones": milestones,
        "segments": segments,
        "finite_pool_80ep": subsampling,
        "expert_cap5_80ep": cap_stats,
        "status_note_80ep": note_stats,
        "per_task_80ep_summary": dist_summary,
        "tasks_c2r_le_30_80ep": [x for x in per_task if x["rand_pct_80"] <= 30.0],
        "tasks_domain_gap_80ep": [x for x in per_task if x["clean_pct_80"] >= 70.0 and x["rand_pct_80"] <= 30.0],
        "tasks_both_low_80ep": [x for x in per_task if x["clean_pct_80"] <= 55.0 and x["rand_pct_80"] <= 35.0],
        "all_50_tasks_sorted_by_c2r_80ep": per_task,
    }


def task_cluster_bootstrap(task_diffs: list[float], rng: np.random.Generator) -> dict[str, float]:
    arr = np.array(task_diffs, dtype=np.float64)
    k = len(arr)
    idx = rng.integers(0, k, size=(N_BOOTSTRAP, k))
    means = arr[idx].mean(axis=1)
    return {
        "task_eq_delta_pp": round(float(arr.mean()), 4),
        "ci_low_pp": round(float(np.percentile(means, 2.5)), 4),
        "ci_high_pp": round(float(np.percentile(means, 97.5)), 4),
    }


def compare_two_runs(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    max_ep_b: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out = {}
    for s in ("demo_clean", "demo_randomized"):
        a_s = [r for r in rows_a if r["setting"] == s]
        b_s = [r for r in rows_b if r["setting"] == s and r["episode"] <= max_ep_b]

        # 1) Episode-index matching up to max_ep_b
        a_ep = {(r["task"], r["episode"]): r for r in a_s if r["episode"] <= max_ep_b}
        b_ep = {(r["task"], r["episode"]): r for r in b_s}
        common_ep = sorted(set(a_ep.keys()) & set(b_ep.keys()))
        mismatched = 0
        tasks_mis = set()
        for k in common_ep:
            sa, sb = a_ep[k]["seed"], b_ep[k]["seed"]
            if sa is None or sb is None or sa != sb:
                mismatched += 1
                tasks_mis.add(k[0])

        # 2) Exact seed matching across ALL episodes of A and B (same setting & task)
        a_seed = {(r["task"], r["seed"]): r for r in a_s if r["seed"] is not None}
        b_seed = {(r["task"], r["seed"]): r for r in b_s if r["seed"] is not None}
        common_seed = sorted(set(a_seed.keys()) & set(b_seed.keys()))
        n11 = n01 = n10 = n00 = 0
        by_task_pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for k in common_seed:
            va = a_seed[k]["success"]
            vb = b_seed[k]["success"]
            by_task_pairs[k[0]].append((va, vb))
            if va == 1 and vb == 1:
                n11 += 1
            elif va == 0 and vb == 1:
                n01 += 1
            elif va == 1 and vb == 0:
                n10 += 1
            else:
                n00 += 1
        n_pairs = len(common_seed)
        a_suc = n11 + n10
        b_suc = n11 + n01
        task_diffs = [100.0 * (sum(vb for _, vb in ps) - sum(va for va, _ in ps)) / len(ps) for ps in by_task_pairs.values()]
        boot = task_cluster_bootstrap(task_diffs, rng)
        p_mcnemar = exact_binomial_two_sided(n01, n01 + n10)

        # 3) Prefix convergence trajectory N = 1..max_ep_b (both unpaired prefix and seed-matched up to ep<=N)
        traj = []
        for n in range(1, max_ep_b + 1):
            a_sub = [r for r in a_s if r["episode"] <= n]
            b_sub = [r for r in b_s if r["episode"] <= n]
            a_n_pct = 100.0 * sum(r["success"] for r in a_sub) / len(a_sub)
            b_n_pct = 100.0 * sum(r["success"] for r in b_sub) / len(b_sub)
            # Also seed-matched within ep<=n of both runs
            am = {(r["task"], r["seed"]): r["success"] for r in a_sub if r["seed"] is not None}
            bm = {(r["task"], r["seed"]): r["success"] for r in b_sub if r["seed"] is not None}
            cm = set(am.keys()) & set(bm.keys())
            sm_01 = sum(1 for k in cm if am[k] == 0 and bm[k] == 1)
            sm_10 = sum(1 for k in cm if am[k] == 1 and bm[k] == 0)
            sm_delta = 100.0 * (sm_01 - sm_10) / len(cm) if cm else 0.0
            traj.append({
                "N": n,
                "a_prefix_pct": round(a_n_pct, 4),
                "b_prefix_pct": round(b_n_pct, 4),
                "prefix_delta_b_minus_a_pp": round(b_n_pct - a_n_pct, 4),
                "seed_matched_n": len(cm),
                "seed_matched_delta_pp": round(sm_delta, 4),
                "seed_matched_p": round(exact_binomial_two_sided(sm_01, sm_01 + sm_10), 6),
            })

        out[s] = {
            "episode_index_alignment": {
                "aligned_positions": len(common_ep),
                "mismatched_seed_count": mismatched,
                "mismatched_seed_pct": round(100.0 * mismatched / len(common_ep), 2),
                "tasks_with_mismatch": len(tasks_mis),
            },
            "exact_seed_matching": {
                "n_pairs": n_pairs,
                "tasks_covered": len(by_task_pairs),
                "a_suc": a_suc,
                "b_suc": b_suc,
                "a_pct": round(100.0 * a_suc / n_pairs, 4),
                "b_pct": round(100.0 * b_suc / n_pairs, 4),
                "pooled_delta_b_minus_a_pp": round(100.0 * (b_suc - a_suc) / n_pairs, 4),
                "both_win": n11,
                "only_b_win": n01,
                "only_a_win": n10,
                "both_fail": n00,
                "total_flips": n01 + n10,
                "flip_rate_pct": round(100.0 * (n01 + n10) / n_pairs, 2),
                "mcnemar_exact_p": round(p_mcnemar, 6),
                "task_cluster_bootstrap": boot,
            },
            "prefix_convergence": traj,
        }
    return out


def analyze_early_10tasks(rng: np.random.Generator) -> dict[str, Any]:
    runs = {
        "main30k": load_nyu_csv("main30k_first10tasks_20ep_episodes.csv"),
        "main40k": load_nyu_csv("main40k_first10tasks_20ep_episodes.csv"),
        "strong40k10k": load_nyu_csv("strong40k10k_first10tasks_20ep_episodes.csv"),
    }
    summary = {}
    for name, rows in runs.items():
        s_out = {}
        for s in ("demo_clean", "demo_randomized"):
            sub = [r for r in rows if r["setting"] == s]
            suc = sum(r["success"] for r in sub)
            s_out[s] = {"suc": suc, "tot": len(sub), "pct": round(100.0 * suc / len(sub), 2)}
        summary[name] = s_out

    # Seed-matched 40k -> 40k+10k and 30k -> 40k
    pair_40_to_4010 = compare_two_runs(runs["main40k"], runs["strong40k10k"], 20, rng)
    pair_30_to_40 = compare_two_runs(runs["main30k"], runs["main40k"], 20, rng)
    return {
        "totals": summary,
        "seed_paired_main30k_to_main40k": {
            s: pair_30_to_40[s]["exact_seed_matching"] for s in ("demo_clean", "demo_randomized")
        },
        "seed_paired_main40k_to_40k10k": {
            s: pair_40_to_4010[s]["exact_seed_matching"] for s in ("demo_clean", "demo_randomized")
        },
    }


def analyze_training_curves() -> dict[str, Any]:
    files = {
        "early_main40k": "train_early_main40k.csv.gz",
        "early_strong40k10k": "train_early_strong40k10k.csv.gz",
        "stage1_scratch22k": "train_stage1_scratch22k.csv.gz",
        "stage2_cont8k": "train_stage2_cont8k.csv.gz",
        "stage3_v3uni15k": "train_stage3_v3uni15k.csv.gz",
    }
    res = {}
    for key, fname in files.items():
        by_src: dict[int, list[dict[str, float]]] = defaultdict(list)
        all_rows = []
        with gzip.open(NYU_DIR / fname, "rt", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rec = {
                    "src": int(r["source_file_index"]),
                    "step": int(r["step"]),
                    "wall_time": float(r["wall_time"]) if r["wall_time"] else math.nan,
                    "vla_loss": float(r["vla_loss"]) if r["vla_loss"] else math.nan,
                    "depth_loss": float(r["depth_loss"]) if r["depth_loss"] else math.nan,
                    "video_loss": float(r["video_loss"]) if r["video_loss"] else math.nan,
                    "loss": float(r["loss"]) if r["loss"] else math.nan,
                    "lr": float(r["lr"]) if r["lr"] else math.nan,
                    "step_time_s": float(r["step_time_s"]) if r["step_time_s"] else math.nan,
                }
                by_src[rec["src"]].append(rec)
                all_rows.append(rec)

        # Deduplicate by step keeping latest source_file_index for clean progression stats
        dedup = {}
        for r in all_rows:
            dedup[r["step"]] = r
        ordered = [dedup[s] for s in sorted(dedup.keys())]

        # Compute per-segment wall-clock s/step and total active wall hours
        seg_stats = []
        total_wall_s = 0.0
        total_steps_span = 0
        for src_id in sorted(by_src.keys()):
            seg = sorted(by_src[src_id], key=lambda x: x["step"])
            if len(seg) >= 2:
                dt = seg[-1]["wall_time"] - seg[0]["wall_time"]
                ds = seg[-1]["step"] - seg[0]["step"]
                w_sps = dt / ds if ds > 0 else math.nan
                st_vals = [x["step_time_s"] for x in seg if not math.isnan(x["step_time_s"])]
                total_wall_s += dt
                total_steps_span += ds
                seg_stats.append({
                    "source_file_index": src_id,
                    "step_start": seg[0]["step"],
                    "step_end": seg[-1]["step"],
                    "steps_span": ds,
                    "wall_s_per_step": round(w_sps, 3),
                    "median_steptime_s": round(float(np.median(st_vals)), 3) if st_vals else None,
                    "wall_hours": round(dt / 3600.0, 2),
                })

        vla_all = [x["vla_loss"] for x in ordered if not math.isnan(x["vla_loss"])]
        st_all = [x["step_time_s"] for x in ordered if not math.isnan(x["step_time_s"])]
        res[key] = {
            "num_restarts": len(by_src),
            "min_step": ordered[0]["step"],
            "max_step": ordered[-1]["step"],
            "unique_steps": len(ordered),
            "overall_wall_s_per_step": round(total_wall_s / total_steps_span, 3) if total_steps_span > 0 else None,
            "median_steptime_s": round(float(np.median(st_all)), 3) if st_all else None,
            "total_wall_hours": round(total_wall_s / 3600.0, 2),
            "vla_loss_first100_mean": round(float(np.mean(vla_all[:100])), 5),
            "vla_loss_last100_mean": round(float(np.mean(vla_all[-100:])), 5),
            "segments": seg_stats,
        }
    return res


def write_summary_md(data: dict[str, Any]) -> None:
    lines = [
        "# NYU Exported Data Verification Summary",
        "",
        f"- Generated (UTC): `{data['metadata']['generated_utc']}`",
        f"- SHA256SUMS.txt verified: **{data['sha256_check']['files_checked']} files, {len(data['sha256_check']['mismatches'])} mismatches**",
        f"- First-20 cross-check vs `s22k8k_20ep_episodes.csv`: **{data['first20_crosscheck']['checked_rows']} rows, {data['first20_crosscheck']['mismatches']} mismatches**",
        "",
        "## 1. Submitted `22k+8k` 80-Episode Pool",
        "",
        "| Depth | C2C (%) | C2R (%) | Mean (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k in ("N7", "N10", "N20", "N40", "N50", "N60", "N80"):
        m = data["s22k8k_80ep"]["milestones"][k]
        lines.append(f"| N={m['N']} | {m['clean_suc']}/{m['attempts_per_setting']} ({m['clean_pct']:.2f}%) | {m['rand_suc']}/{m['attempts_per_setting']} ({m['rand_pct']:.2f}%) | {m['mean_pct']:.2f}% |")

    sub_c = data["s22k8k_80ep"]["finite_pool_80ep"]["demo_clean"]["N10"]
    sub_r = data["s22k8k_80ep"]["finite_pool_80ep"]["demo_randomized"]["N10"]
    lines += [
        "",
        f"- **Finite-pool 80-ep subsampling at N=10 (5,000 trials)**:",
        f"  - C2C obs `84.20%` vs 95% band `[{sub_c['p2_5_pct']:.2f}%, {sub_c['p97_5_pct']:.2f}%]`, draws >= obs: `{sub_c['draws_ge_obs']}/5000` (p={sub_c['tail_prob_ge_obs']:.4f})",
        f"  - C2R obs `65.40%` vs 95% band `[{sub_r['p2_5_pct']:.2f}%, {sub_r['p97_5_pct']:.2f}%]`, draws >= obs: `{sub_r['draws_ge_obs']}/5000` (p={sub_r['tail_prob_ge_obs']:.6f})",
        "",
        "## 2. Same-Protocol Long Paired Comparisons (`22k+8k` vs `+5k` and `+6k`)",
        "",
    ]
    for label, comp in [("22k+8k vs +5k (50 ep)", data["vs_plus5k_50ep"]), ("22k+8k vs +6k (20 ep)", data["vs_plus6k_20ep"])]:
        for s in ("demo_clean", "demo_randomized"):
            ep = comp[s]["episode_index_alignment"]
            sm = comp[s]["exact_seed_matching"]
            bt = sm["task_cluster_bootstrap"]
            lines.append(
                f"- **{label} [{s}]**: index mismatch `{ep['mismatched_seed_count']}/{ep['aligned_positions']} ({ep['mismatched_seed_pct']:.2f}%, {ep['tasks_with_mismatch']}/50 tasks)` | "
                f"seed-matched `{sm['n_pairs']}` pairs: `{sm['a_suc']}->{sm['b_suc']}` (`{sm['pooled_delta_b_minus_a_pp']:+.2f} pp` pooled, `{bt['task_eq_delta_pp']:+.2f} pp` task-eq, boot 95% CI `[{bt['ci_low_pp']:+.2f}, {bt['ci_high_pp']:+.2f}]`), "
                f"only-A/only-B = `{sm['only_a_win']}/{sm['only_b_win']}` (flips `{sm['total_flips']}`, `{sm['flip_rate_pct']:.1f}%`), McNemar `p={sm['mcnemar_exact_p']:.4f}`"
            )

    lines += ["", "## 3. Early 10-Task Progression (Old Protocol, 20 ep/task)", ""]
    for name, tot in data["early_10tasks"]["totals"].items():
        lines.append(f"- `{name}`: C2C `{tot['demo_clean']['suc']}/200 ({tot['demo_clean']['pct']:.1f}%)`, C2R `{tot['demo_randomized']['suc']}/200 ({tot['demo_randomized']['pct']:.1f}%)`")
    for k, comp in [("30k->40k", data["early_10tasks"]["seed_paired_main30k_to_main40k"]), ("40k->40k+10k", data["early_10tasks"]["seed_paired_main40k_to_40k10k"])]:
        for s in ("demo_clean", "demo_randomized"):
            sm = comp[s]
            lines.append(f"  - Seed-paired `{k}` [{s}]: `{sm['n_pairs']}` pairs, `{sm['a_suc']}->{sm['b_suc']}` (`{sm['pooled_delta_b_minus_a_pp']:+.2f} pp`, only-A/only-B `{sm['only_a_win']}/{sm['only_b_win']}`, p=`{sm['mcnemar_exact_p']:.4f}`)")

    lines += ["", "## 4. Training Scalar Curves (TensorBoard Wall-Clock & VLA Loss)", ""]
    for k, tc in data["training_curves"].items():
        lines.append(
            f"- `{k}`: steps `{tc['min_step']}..{tc['max_step']}` ({tc['num_restarts']} segments), wall `{tc['overall_wall_s_per_step']} s/step` (median `{tc['median_steptime_s']} s`), total `{tc['total_wall_hours']} h`, VLA loss `{tc['vla_loss_first100_mean']:.4f} -> {tc['vla_loss_last100_mean']:.4f}`"
        )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    sha_check = verify_sha256sums()
    assert not sha_check["mismatches"], f"SHA256 mismatch: {sha_check['mismatches']}"

    long_rows = load_nyu_csv("s22k8k_8k_long_episodes.csv")
    plus5k_rows = load_nyu_csv("s22k8k_v3uni5k_long_episodes.csv")
    plus6k_rows = load_nyu_csv("s22k8k_v3uni6k_20ep_episodes.csv")

    f20 = crosscheck_first20(long_rows)
    assert f20.get("mismatches", 0) == 0, f"First-20 mismatch: {f20}"

    data = {
        "metadata": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "rng_seed": RNG_SEED,
            "n_subsample": N_SUBSAMPLE,
            "n_bootstrap": N_BOOTSTRAP,
        },
        "sha256_check": sha_check,
        "first20_crosscheck": f20,
        "s22k8k_80ep": analyze_80ep_pool(long_rows, rng),
        "vs_plus5k_50ep": compare_two_runs(long_rows, plus5k_rows, 50, rng),
        "vs_plus6k_20ep": compare_two_runs(long_rows, plus6k_rows, 20, rng),
        "early_10tasks": analyze_early_10tasks(rng),
        "training_curves": analyze_training_curves(),
    }
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    write_summary_md(data)
    print("Wrote", OUT_JSON.name, "and", OUT_MD.name)


if __name__ == "__main__":
    main()
