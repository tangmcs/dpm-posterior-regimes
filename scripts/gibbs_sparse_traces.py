#!/usr/bin/env python3
"""
Figure 4.2 — Gibbs sampler dynamics across all four eta_V regimes.

(A) K(t) on log scale: cluster count over sweeps.
(B) Split rate: fraction of word types split across clusters.

Reads checkpoint data from data/checkpoints/{regime}_metrics.csv.
"""

import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from notation import SCHEDULE_NAMES
from plotting import (thesis_style, save_figure,
                      REGIME_COLORS, REGIME_LINESTYLES, add_panel_labels)

DIR_PREFIX_TO_REGIME = {
    "sparsity": "sparse", "coherence": "critical",
    "fixed": "fixed", "dense": "dense",
}
REGIME_ORDER = ["sparse", "critical", "fixed", "dense"]
LABELS = {
    "sparse":   r"Sparse ($\eta_V = c_s/V^2$)",
    "critical": r"Critical ($\eta_V = c/V$)",
    "fixed":    r"Fixed ($\eta_V = \eta_0$)",
    "dense":    r"Dense ($\eta_V = \log V$)",
}


def load_regime_data(data_dir):
    ckpt_dir = data_dir / "checkpoints"
    data = {}
    unique_words = None

    for prefix, regime in DIR_PREFIX_TO_REGIME.items():
        csv_path = ckpt_dir / f"{prefix}_metrics.csv"
        if not csv_path.exists():
            continue
        data[regime] = pd.read_csv(csv_path)
        print(f"  {regime:10s}: {len(data[regime])} rows")

        if unique_words is None:
            pkl_path = ckpt_dir / f"{prefix}_final_checkpoint.pkl"
            if pkl_path.exists():
                try:
                    with open(pkl_path, "rb") as f:
                        ckpt = pickle.load(f)
                    words = set()
                    for wc in ckpt["clusters"].values():
                        words.update(wc.keys())
                    unique_words = len(words)
                except Exception:
                    pass

    return data, unique_words


def smooth(y, window=3):
    if len(y) < window:
        return y
    return pd.Series(y).rolling(window, min_periods=1, center=True).mean().values


def main():
    thesis_style()
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.15,
                         "grid.linewidth": 0.5})

    data_dir = Path(__file__).resolve().parents[1] / "data"
    print("Loading regime data ...")
    data, unique_words = load_regime_data(data_dir)
    if not data:
        print("ERROR: no checkpoint data found")
        sys.exit(1)
    print(f"  Unique word types: {unique_words}")

    fig, axes = plt.subplots(2, 1, figsize=(6.0, 6.0), sharex=True)
    fig.subplots_adjust(hspace=0.08)

    lw = {"sparse": 2.0, "critical": 1.5, "fixed": 1.5, "dense": 1.5}

    # --- Panel A: K(t) on log scale ---
    ax = axes[0]
    handles = []
    for regime in REGIME_ORDER:
        if regime not in data:
            continue
        df = data[regime]
        y = smooth(df["K"].values, window=3)
        ln, = ax.plot(df["iteration"], y,
                      color=REGIME_COLORS[regime],
                      linestyle=REGIME_LINESTYLES[regime],
                      linewidth=lw[regime], label=LABELS[regime])
        handles.append(ln)
        ax.plot(df["iteration"].iloc[-1], y[-1], marker="o", markersize=4,
                color=REGIME_COLORS[regime], zorder=5)

    if unique_words:
        ax.axhline(unique_words, color="0.45", ls=":", lw=0.8, zorder=0)
        ax.text(250, unique_words * 1.12,
                f"$W = {unique_words}$  (unique word types)",
                fontsize=8.5, color="0.35", ha="left", va="bottom")

    ax.set_yscale("log")
    ax.set_ylabel(r"$K(t)$  (number of clusters)")
    ax.set_ylim(5, unique_words * 2.0)
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.yaxis.get_major_formatter().set_scientific(False)
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    for regime in REGIME_ORDER:
        if regime not in data:
            continue
        df = data[regime]
        k_final = int(df["K"].iloc[-1])
        ax.annotate(f"{k_final}",
                    xy=(df["iteration"].iloc[-1], k_final),
                    xytext=(8, 0), textcoords="offset points",
                    fontsize=7.5, color=REGIME_COLORS[regime],
                    va="center", ha="left", fontweight="bold")

    ax.legend(handles=handles, loc="center left", frameon=True,
              edgecolor="0.80", fancybox=False, framealpha=1.0,
              borderpad=0.4, handlelength=2.2, fontsize=8.5)

    # --- Panel B: split rate ---
    ax = axes[1]
    final_sr = {}
    for regime in REGIME_ORDER:
        if regime not in data:
            continue
        df = data[regime]
        win = 7 if regime == "dense" else 3
        y = smooth(df["split_rate"].values, window=win)
        ax.plot(df["iteration"], y, color=REGIME_COLORS[regime],
                linestyle=REGIME_LINESTYLES[regime], linewidth=lw[regime])
        ax.plot(df["iteration"].iloc[-1], y[-1], marker="o", markersize=4,
                color=REGIME_COLORS[regime], zorder=5)
        final_sr[regime] = y[-1]

    # Shaded band marking the C_sparse region (split rate < 0.01)
    ax.axhspan(-0.03, 0.01, color=REGIME_COLORS["sparse"], alpha=0.06, zorder=0)
    ax.text(0.50, 0.14, r"$\mathcal{C}_{\mathrm{sparse}}$: no word splitting",
            transform=ax.transAxes, fontsize=8,
            color=REGIME_COLORS["sparse"], alpha=0.8,
            ha="center", va="bottom")

    ax.set_xlabel(r"Gibbs sweep $t$")
    ax.set_ylabel("Split rate")
    ax.set_ylim(-0.03, 1.05)

    # Offset labels vertically to avoid overlap
    sorted_r = sorted(final_sr.keys(), key=lambda r: final_sr[r])
    prev_y, label_pos = -999, {}
    for regime in sorted_r:
        yv = final_sr[regime]
        if abs(yv - prev_y) < 0.06:
            yv = prev_y + 0.06
        label_pos[regime] = yv
        prev_y = yv

    for regime in REGIME_ORDER:
        if regime not in final_sr:
            continue
        df = data[regime]
        sr = final_sr[regime]
        ax.annotate(f"{sr:.2f}",
                    xy=(df["iteration"].iloc[-1], sr),
                    xytext=(8, (label_pos[regime] - sr) * 80),
                    textcoords="offset points",
                    fontsize=7.5, color=REGIME_COLORS[regime],
                    va="center", ha="left", fontweight="bold")

    # Shared formatting
    add_panel_labels(axes)
    for a in axes:
        a.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{int(x)}" if x < 1e4 else f"{int(x/1e3)}k"))
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.align_ylabels(axes)

    out = Path(__file__).resolve().parents[1] / "figures" / "fig_4_2_sparse_sampler_dynamics"
    save_figure(fig, out)

    # Print summary table
    print(f"\n{'Regime':10s}  {'K_init':>7s}  {'K_final':>7s}  "
          f"{'K/W':>7s}  {'split_final':>11s}")
    print("-" * 50)
    for regime in REGIME_ORDER:
        if regime not in data:
            continue
        df = data[regime]
        k0, kf = df["K"].iloc[0], df["K"].iloc[-1]
        sr = df["split_rate"].iloc[-1]
        ratio = kf / unique_words if unique_words else float("nan")
        print(f"{regime:10s}  {k0:7.0f}  {kf:7.0f}  {ratio:7.3f}  {sr:11.4f}")

    plt.close(fig)
    print("\nFigure 4.2 complete.")


if __name__ == "__main__":
    main()
