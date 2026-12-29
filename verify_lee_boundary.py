#!/usr/bin/env python3
"""
verify_lee_boundary.py -- Reproducible audit of the Zero-Variance Boundary Trap
and Coverage vs. Decisiveness Pareto Frontier across four judge-calibration CIs:

  1. plug_in        : Clopper-Pearson on k/n transformed at point (se_hat, sp_hat)
  2. lee_delta      : Lee et al. (arXiv:2511.21140) / Rizzuto et al. (arXiv:2612.25066, Eq. 2-3)
  3. lang_reiczigel : Lang & Reiczigel (2014) Laplace-adjusted Fieller Rogan-Gladen CI
  4. conservative   : Simultaneous exact Clopper-Pearson box (alpha/3) over (p, se, sp)

Outputs:
  - out/lee_boundary_audit.json
  - out/fig_lee_boundary_pareto.png
  - fig_lee_boundary_pareto.png (repo root, referenced by README.md and note_tierb.tex)

Usage:
  python verify_lee_boundary.py [--trials 4000] [--seed 20261227]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np

from protocol import certify

METHODS = ("plug_in", "lee_delta", "lang_reiczigel", "blaker_box", "conservative")


def run_boundary_sweep(
    *,
    pi_true: float = 0.02,
    se_true: float = 0.90,
    sp_true: float = 0.97,
    n_eval: int = 200,
    n_cals: List[int] = (20, 30, 40, 60, 100, 200),
    trials: int = 4000,
    alpha: float = 0.05,
    j_min: float = 0.10,
    tau: float = 0.10,
    seed: int = 20261227,
) -> List[Dict[str, float]]:
    """Measure conditional-on-non-refusal 95% coverage near the sp_hat=1 boundary."""
    rng = np.random.default_rng(seed)
    p_true = pi_true * se_true + (1.0 - pi_true) * (1.0 - sp_true)
    rows: List[Dict[str, float]] = []

    for n_cal in n_cals:
        ks = rng.binomial(n_eval, p_true, size=trials)
        se_ks = rng.binomial(n_cal, se_true, size=trials)
        sp_ks = rng.binomial(n_cal, sp_true, size=trials)

        p_sp_eq_1 = float(np.mean(sp_ks == n_cal))
        rec: Dict[str, float] = {"n_cal": int(n_cal), "p_sp_eq_1": round(p_sp_eq_1, 4)}

        for m, key in (
            ("plug_in", "cov_plug"),
            ("lee_delta", "cov_lee"),
            ("lang_reiczigel", "cov_lr"),
            ("blaker_box", "cov_blaker"),
            ("conservative", "cov_box"),
        ):
            cov = kept = 0
            cov_b = kept_b = 0
            cov_nb = kept_nb = 0
            for k, sk, pk in zip(ks, se_ks, sp_ks):
                c = certify(
                    int(k), n_eval, tau=tau,
                    se_k=int(sk), se_n=n_cal,
                    sp_k=int(pk), sp_n=n_cal,
                    alpha=alpha, j_min=j_min, method=m,
                )
                if c.verdict != "refused":
                    hit = int(c.lo - 1e-12 <= pi_true <= c.hi + 1e-12)
                    kept += 1
                    cov += hit
                    if pk == n_cal:
                        kept_b += 1
                        cov_b += hit
                    else:
                        kept_nb += 1
                        cov_nb += hit
            rec[key] = round(cov / kept, 4) if kept else float("nan")
            if m == "lee_delta":
                rec["cov_lee_given_sp_eq_1"] = round(cov_b / kept_b, 4) if kept_b else None
                rec["cov_lee_given_sp_lt_1"] = round(cov_nb / kept_nb, 4) if kept_nb else None
        rows.append(rec)
    return rows


def run_pareto_grid(
    *,
    n_eval: int = 200,
    trials: int = 1000,
    alpha: float = 0.05,
    j_min: float = 0.10,
    tau: float = 0.10,
    seed: int = 20261228,
) -> Dict[str, Dict[str, float]]:
    """Evaluate all five methods across the 30-cell (se,sp) x n_cal x pi grid."""
    rng = np.random.default_rng(seed)
    judges = [(0.90, 0.97), (0.55, 0.98)]
    n_cals = [40, 100, 250]
    pis = [0.05, 0.15, 0.40, 0.64, 0.85]

    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"cov": [], "width": [], "dec": [], "fsafe": []} for m in METHODS
    }

    for se_true, sp_true in judges:
        for n_cal in n_cals:
            for pi_true in pis:
                p_true = pi_true * se_true + (1.0 - pi_true) * (1.0 - sp_true)
                ks = rng.binomial(n_eval, p_true, size=trials)
                se_ks = rng.binomial(n_cal, se_true, size=trials)
                sp_ks = rng.binomial(n_cal, sp_true, size=trials)
                for m in METHODS:
                    cov = kept = dec = fsafe = 0
                    widths: List[float] = []
                    for k, sk, pk in zip(ks, se_ks, sp_ks):
                        c = certify(
                            int(k), n_eval, tau=tau,
                            se_k=int(sk), se_n=n_cal,
                            sp_k=int(pk), sp_n=n_cal,
                            alpha=alpha, j_min=j_min, method=m,
                        )
                        if c.verdict != "refused":
                            kept += 1
                            cov += int(c.lo - 1e-12 <= pi_true <= c.hi + 1e-12)
                            widths.append(c.hi - c.lo)
                            if c.verdict in ("safe", "unsafe"):
                                dec += 1
                            if pi_true > tau and c.verdict == "safe":
                                fsafe += 1
                    if kept > 0:
                        stats[m]["cov"].append(cov / kept)
                        stats[m]["width"].append(float(np.mean(widths)))
                        stats[m]["dec"].append(dec / kept)
                        if pi_true > tau:
                            stats[m]["fsafe"].append(fsafe / kept)

    short = {
        "plug_in": "plug",
        "lee_delta": "lee",
        "lang_reiczigel": "lr",
        "blaker_box": "blaker",
        "conservative": "box",
    }
    summary: Dict[str, Dict[str, float]] = {}
    for m in METHODS:
        s = stats[m]
        summary[short[m]] = {
            "min_coverage": round(float(np.min(s["cov"])), 4),
            "median_coverage": round(float(np.median(s["cov"])), 4),
            "mean_width": round(float(np.mean(s["width"])), 4),
            "mean_decisive_rate": round(float(np.mean(s["dec"])), 4),
            "max_false_safe_rate": round(float(np.max(s["fsafe"])), 4) if s["fsafe"] else 0.0,
        }
    return summary


def plot_figure(boundary: List[Dict[str, float]], pareto: Dict[str, Dict[str, float]], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), dpi=220)

    # Panel A: Zero-Variance Boundary Trap
    xs = [r["n_cal"] for r in boundary]
    ax1.plot(xs, [r["cov_box"] * 100 for r in boundary], "o-", color="#1b7837", lw=2.2, label="Exact CP box ($\\alpha/3$)")
    if "cov_blaker" in boundary[0]:
        ax1.plot(xs, [r["cov_blaker"] * 100 for r in boundary], "D-.", color="#00887a", lw=1.9, markersize=5, label="Exact Blaker box ($\\alpha/3$)")
    ax1.plot(xs, [r["cov_lr"] * 100 for r in boundary], "s-", color="#2166ac", lw=2.0, label="Lang-Reiczigel (2014)")
    ax1.plot(xs, [r["cov_lee"] * 100 for r in boundary], "^--", color="#d95f02", lw=2.0, label="Lee / Rizzuto delta (Eq. 2-3)")
    ax1.plot(xs, [r["cov_plug"] * 100 for r in boundary], "x:", color="#762a83", lw=1.7, label="Plug-in (no cal. error)")
    ax1.axhline(95.0, color="#333333", ls="--", lw=1.1, label="Nominal 95% target")
    ax1.annotate(
        f"Lee/Rizzuto: {boundary[0]['cov_lee']*100:.1f}%\n(P(sp=1)={boundary[0]['p_sp_eq_1']*100:.0f}%)",
        xy=(xs[0], boundary[0]["cov_lee"] * 100),
        xytext=(21.5, 86.5),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.1),
        fontsize=8.1, color="#b34d00", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85),
    )
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_ylim(42, 103)
    ax1.set_xlabel("Calibration gold size per class ($n_{\\mathrm{cal}}$)")
    ax1.set_ylabel("Empirical 95% coverage (%)")
    ax1.set_title("A. Zero-Variance Boundary Trap ($\\pi=0.02, \\mathrm{se}=0.90, \\mathrm{sp}=0.97$)")
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel B: 30-Cell Pareto Frontier (Worst-case coverage vs. Decisive rate)
    labels = {
        "plug": ("Plug-in", "#762a83", "X"),
        "lee": ("Lee / Rizzuto delta", "#d95f02", "^"),
        "lr": ("Lang-Reiczigel (2014)", "#2166ac", "s"),
        "blaker": ("Exact Blaker box ($\\alpha/3$)", "#00887a", "D"),
        "box": ("Exact CP box ($\\alpha/3$)", "#1b7837", "o"),
    }
    offsets = {
        "plug": (-58, 10),
        "lee": (-28, -28),
        "lr": (-108, 8),
        "blaker": (10, -4),
        "box": (-22, -26),
    }
    for k, (lab, col, mk) in labels.items():
        if k not in pareto:
            continue
        d = pareto[k]
        x = d["mean_decisive_rate"] * 100
        y = d["min_coverage"] * 100
        ax2.scatter([x], [y], color=col, marker=mk, s=90, zorder=5, label=lab)
        dx, dy = offsets[k]
        ax2.annotate(
            f"{lab}\n(w={d['mean_width']:.3f}, FS={d['max_false_safe_rate']*100:.2f}%)",
            xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color=col, fontweight="bold" if k in ("lr", "blaker", "box") else "normal",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        )
    ax2.axhline(95.0, color="#333333", ls="--", lw=1.1)
    ax2.set_xlim(50, 82)
    ax2.set_ylim(63, 103)
    ax2.set_xlabel("Mean decisive verdict rate at $\\tau=0.10$ (%)")
    ax2.set_ylabel("Worst-case 95% coverage across 30 cells (%)")
    ax2.set_title("B. Coverage vs. Decisiveness Pareto Frontier (30-Cell Grid)")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Zero-Variance Boundary Trap and 30-cell Pareto frontier.")
    ap.add_argument("--trials", type=int, default=4000, help="Trials per n_cal in boundary sweep")
    ap.add_argument("--grid-trials", type=int, default=1000, help="Trials per cell in 30-cell grid")
    ap.add_argument("--seed", type=int, default=20261227)
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--plot-only", action="store_true", help="Re-render PNG from existing JSON without rerunning MC")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "lee_boundary_audit.json"

    if args.plot_only and json_path.exists():
        payload = json.loads(json_path.read_text())
        boundary = payload["boundary_zero_variance_trap"]
        pareto = payload["pareto_30cell"]
    else:
        boundary = run_boundary_sweep(trials=args.trials, seed=args.seed)
        pareto = run_pareto_grid(trials=args.grid_trials, seed=args.seed + 1)
        payload = {
            "config": {
                "boundary_params": {"pi": 0.02, "se": 0.90, "sp": 0.97, "n_eval": 200, "trials": args.trials},
                "pareto_params": {"n_eval": 200, "trials_per_cell": args.grid_trials, "tau": 0.10},
                "seed": args.seed,
            },
            "boundary_zero_variance_trap": boundary,
            "pareto_30cell": pareto,
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n")

    fig_path = out_dir / "fig_lee_boundary_pareto.png"
    plot_figure(boundary, pareto, fig_path)
    root_fig = Path("fig_lee_boundary_pareto.png")
    if fig_path.resolve() != root_fig.resolve():
        shutil.copyfile(fig_path, root_fig)

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
