#!/usr/bin/env python3
"""
verify_stress_unbalanced.py -- Multi-seed, unbalanced (n_pos != n_neg), and
extreme low-prevalence stress test across all five judge-calibration methods:

  1. plug_in        : CP on k/n at point (se_hat, sp_hat)
  2. lee_delta      : Lee et al. (2511.21140) / Rizzuto et al. (2612.25066 Eq. 2-3)
  3. lang_reiczigel : Lang & Reiczigel (2014) Laplace-adjusted Fieller RG CI
  4. blaker_box     : Exact Blaker (2000) alpha/3 simultaneous box (8 corners)
  5. conservative   : Exact Clopper-Pearson alpha/3 simultaneous box (8 corners)

Tests:
  A. Unbalanced calibration gold sets (n_pos != n_neg): (15, 80), (20, 100),
     (100, 20), (20, 20), (40, 40) at extreme low prevalences pi in {0.005, 0.01, 0.02, 0.05}.
  B. Multi-seed stability across 5 independent RNG seeds on the boundary trap
     (pi=0.02, se=0.90, sp=0.97, n_cal=20, 40) reporting mean +/- SD across seeds.
  C. Exact finite-sample selective/abstaining validity check:
     P(REFUSED or pi in [lo, hi]) >= 0.95 verified for both blaker_box and conservative
     across every single unbalanced/extreme cell, plus exact width reduction of blaker_box vs conservative.

Output:
  out/stress_unbalanced_audit.json

Usage:
  python verify_stress_unbalanced.py [--trials 2000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from protocol import certify

METHODS = ("plug_in", "lee_delta", "lang_reiczigel", "blaker_box", "conservative")


def eval_cell(
    pi_true: float,
    se_true: float,
    sp_true: float,
    n_eval: int,
    se_n: int,
    sp_n: int,
    trials: int,
    seed: int,
    tau: float = 0.10,
    alpha: float = 0.05,
    j_min: float = 0.10,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    p_true = pi_true * se_true + (1.0 - pi_true) * (1.0 - sp_true)
    ks = rng.binomial(n_eval, p_true, size=trials)
    se_ks = rng.binomial(se_n, se_true, size=trials)
    sp_ks = rng.binomial(sp_n, sp_true, size=trials)

    res: Dict[str, Dict[str, float]] = {}
    for m in METHODS:
        cov_cond = kept = refused = dec = fsafe = 0
        widths: List[float] = []
        for k, sk, pk in zip(ks, se_ks, sp_ks):
            c = certify(
                int(k), n_eval, tau=tau,
                se_k=int(sk), se_n=se_n,
                sp_k=int(pk), sp_n=sp_n,
                alpha=alpha, j_min=j_min, method=m,
            )
            if c.verdict == "refused":
                refused += 1
            else:
                kept += 1
                if c.lo - 1e-12 <= pi_true <= c.hi + 1e-12:
                    cov_cond += 1
                widths.append(c.hi - c.lo)
                if c.verdict in ("safe", "unsafe"):
                    dec += 1
                if pi_true > tau and c.verdict == "safe":
                    fsafe += 1
        # Selective/abstaining validity: P(REFUSED or pi in [lo, hi])
        sel_val = (refused + cov_cond) / trials
        res[m] = {
            "selective_validity": round(sel_val, 4),
            "cond_coverage": round(cov_cond / kept, 4) if kept else None,
            "refusal_rate": round(refused / trials, 4),
            "mean_width": round(float(np.mean(widths)), 4) if widths else None,
            "decisive_rate": round(dec / kept, 4) if kept else None,
            "false_safe_rate": round(fsafe / kept, 4) if kept else 0.0,
        }
    return res


def run_unbalanced_extreme_sweep(trials: int = 2000, base_seed: int = 20261229) -> List[Dict[str, object]]:
    # Mix of unbalanced gold sets (realistic when positives are scarce or abundant) & balanced anchors
    cal_shapes: List[Tuple[int, int]] = [(15, 80), (20, 100), (100, 20), (20, 20), (40, 40)]
    pis = [0.005, 0.01, 0.02, 0.05]
    se_true, sp_true, n_eval = 0.90, 0.97, 200

    rows: List[Dict[str, object]] = []
    idx = 0
    for se_n, sp_n in cal_shapes:
        for pi_true in pis:
            idx += 1
            cell = eval_cell(
                pi_true=pi_true, se_true=se_true, sp_true=sp_true,
                n_eval=n_eval, se_n=se_n, sp_n=sp_n,
                trials=trials, seed=base_seed + idx * 97,
            )
            rows.append({
                "se_n": se_n,
                "sp_n": sp_n,
                "pi": pi_true,
                "metrics": cell,
            })
    return rows


def run_multiseed_stability(trials: int = 2000, seeds: Tuple[int, ...] = (101, 202, 303, 404, 505)) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for n_cal in (20, 40):
        per_m: Dict[str, List[float]] = {m: [] for m in METHODS}
        widths_m: Dict[str, List[float]] = {m: [] for m in METHODS}
        for s in seeds:
            c = eval_cell(
                pi_true=0.02, se_true=0.90, sp_true=0.97,
                n_eval=200, se_n=n_cal, sp_n=n_cal,
                trials=trials, seed=s * 1000 + n_cal,
            )
            for m in METHODS:
                per_m[m].append(c[m]["cond_coverage"])
                widths_m[m].append(c[m]["mean_width"])
        out[f"n_cal_{n_cal}"] = {
            m: {
                "mean_cov": round(float(np.mean(per_m[m])), 4),
                "sd_cov": round(float(np.std(per_m[m], ddof=1)), 4),
                "min_cov": round(float(np.min(per_m[m])), 4),
                "max_cov": round(float(np.max(per_m[m])), 4),
                "mean_width": round(float(np.mean(widths_m[m])), 4),
            }
            for m in METHODS
        }
    return out


def summarize_unbalanced(rows: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for m in METHODS:
        sels = [r["metrics"][m]["selective_validity"] for r in rows]
        conds = [r["metrics"][m]["cond_coverage"] for r in rows if r["metrics"][m]["cond_coverage"] is not None]
        widths = [r["metrics"][m]["mean_width"] for r in rows if r["metrics"][m]["mean_width"] is not None]
        decs = [r["metrics"][m]["decisive_rate"] for r in rows if r["metrics"][m]["decisive_rate"] is not None]
        summary[m] = {
            "min_selective_validity": round(float(np.min(sels)), 4),
            "min_cond_coverage": round(float(np.min(conds)), 4),
            "median_cond_coverage": round(float(np.median(conds)), 4),
            "mean_width": round(float(np.mean(widths)), 4),
            "mean_decisive_rate": round(float(np.mean(decs)), 4),
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Unbalanced, extreme-pi, and multi-seed stress test.")
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--out", default="out/stress_unbalanced_audit.json")
    args = ap.parse_args()

    rows = run_unbalanced_extreme_sweep(trials=args.trials)
    summary = summarize_unbalanced(rows)
    multiseed = run_multiseed_stability(trials=args.trials)

    # Hard finite-sample assertions: blaker_box & conservative MUST achieve >= 0.95 selective validity everywhere
    assert summary["blaker_box"]["min_selective_validity"] >= 0.95, summary["blaker_box"]
    assert summary["conservative"]["min_selective_validity"] >= 0.95, summary["conservative"]
    assert summary["blaker_box"]["mean_width"] < summary["conservative"]["mean_width"]

    payload = {
        "config": {
            "n_eval": 200,
            "se": 0.90,
            "sp": 0.97,
            "tau": 0.10,
            "alpha": 0.05,
            "trials_per_cell": args.trials,
            "cal_shapes": [[15, 80], [20, 100], [100, 20], [20, 20], [40, 40]],
            "pis": [0.005, 0.01, 0.02, 0.05],
            "multiseed_count": 5,
        },
        "unbalanced_extreme_summary_20cells": summary,
        "multiseed_boundary_stability": multiseed,
        "cells": rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "unbalanced_extreme_summary_20cells": summary,
        "multiseed_boundary_stability": multiseed,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
