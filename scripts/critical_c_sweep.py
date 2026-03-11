#!/usr/bin/env python3
"""
Figure 4.4 — Sensitivity within the critical family eta_V = c/V.

Three-panel plot showing K, split rate, and purity as functions of c.
Demonstrates the transition from sparse-like (small c) to fixed-like
(large c) behaviour, turning the asymptotic insight into a practical
recommendation for choosing c.

Requires MCMC computation; submit via SLURM for production runs.
"""

import sys
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from notation import SCHEDULE_NAMES
from plotting import thesis_style, save_figure, REGIME_COLORS, add_panel_labels
from dpm_lib import (load_20ng_raw, build_vocab_and_encode,
                     DPMixtureUnigramSampler, compute_metrics)


def run_one(c_val, V_cap, max_docs, min_count, M, iters, burnin, seed):
    """Run sampler with eta_V = c/V for one (c, seed) combination."""
    texts = load_20ng_raw(subset="all")
    docs_ids, vocab = build_vocab_and_encode(
        texts, V=V_cap, max_docs=max_docs, min_count=min_count, rng_seed=seed)
    V_eff = len(vocab)
    flat = [w for doc in docs_ids for w in doc]
    eta = c_val / V_eff

    sampler = DPMixtureUnigramSampler(flat, V=V_eff, M=M, alpha_V=eta,
                                      seed=seed)
    metrics_trace = []
    def cb(s):
        m = compute_metrics(s.get_cluster_word_counts(), V_eff)
        metrics_trace.append(m)
        return m

    sampler.run(iters=iters, burn=burnin, thin=50, callback=cb)
    final = (metrics_trace[-1] if metrics_trace
             else compute_metrics(sampler.get_cluster_word_counts(), V_eff))

    return {"V_eff": V_eff, "K": final["K"],
            "split_rate": final["split_rate"], "purity": final["purity"],
            "n_unique": len(set(flat))}


def main():
    thesis_style()

    c_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    seeds = [42, 123, 456]
    V_cap, max_docs, min_count = 10000, 200, 2
    M, iters, burnin = 0.5, 1000, 500

    results = {c: [] for c in c_values}
    total = len(c_values) * len(seeds)
    done = 0

    for c_val in c_values:
        for seed in seeds:
            done += 1
            print(f"[{done}/{total}] c = {c_val}, seed = {seed}")
            m = run_one(c_val, V_cap, max_docs, min_count, M, iters, burnin,
                        seed)
            results[c_val].append(m)
            print(f"  K={m['K']:.0f}, split={m['split_rate']:.4f}, "
                  f"purity={m['purity']:.4f}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    keys = ["K", "split_rate", "purity"]
    ylabels = [r"$K$ (occupied clusters)", "Split rate", "Purity"]
    panel_titles = ["Occupied topic count", "Word splitting",
                    "Cluster coherence"]

    for ax, key, ylabel, ptitle in zip(axes, keys, ylabels, panel_titles):
        means, stds = [], []
        for c_val in c_values:
            vals = [r[key] for r in results[c_val]]
            means.append(np.mean(vals))
            stds.append(np.std(vals))

        ax.errorbar(c_values, means, yerr=stds,
                    color=REGIME_COLORS["critical"], marker="s",
                    capsize=3, linewidth=1.5, markeredgecolor="white",
                    markeredgewidth=0.5, markersize=6)
        ax.set_xscale("log")
        ax.set_xlabel(r"$c$ in $\eta_V = c/V$")
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle, fontsize=11)

        ax.axvspan(c_values[0] * 0.8, 1.0, alpha=0.06,
                   color=REGIME_COLORS["sparse"])
        ax.axvspan(10.0, c_values[-1] * 1.2, alpha=0.06,
                   color=REGIME_COLORS["fixed"])

    legend_elements = [
        Patch(facecolor=REGIME_COLORS["sparse"], alpha=0.15,
              label="sparse-like"),
        Patch(facecolor=REGIME_COLORS["fixed"], alpha=0.15,
              label="fixed-like"),
    ]
    axes[0].legend(handles=legend_elements, fontsize=8, loc="upper left")

    add_panel_labels(axes)
    fig.tight_layout()

    out = (Path(__file__).resolve().parents[1] / "figures" /
           "fig_4_4_critical_c_sweep")
    save_figure(fig, out)

    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "fig44_data.json", "w") as f:
        json.dump({str(c): results[c] for c in c_values}, f, indent=2)

    plt.close(fig)
    print("Figure 4.4 complete.")


if __name__ == "__main__":
    main()
