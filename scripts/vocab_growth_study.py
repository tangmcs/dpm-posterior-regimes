#!/usr/bin/env python3
"""
Figure 4.6 — Corpus vocabulary growth: K and split rate vs effective V.

Compares critical (eta_V = c/V) vs fixed (eta_V = eta_0) regimes as the
effective vocabulary grows with document count.

(A) K vs V on log-log scale.
(B) Split rate vs V.

Loads from cached fig46_data.json when available.
"""

import sys
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from notation import SCHEDULE_NAMES
from plotting import (thesis_style, save_figure, REGIME_COLORS,
                      REGIME_MARKERS, add_panel_labels)


def plot_from_data(results, out_path):
    thesis_style()
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.15,
                         "grid.linewidth": 0.5})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    lw = {"critical": 1.8, "fixed": 1.8}

    # Panel A: K vs V (log-log)
    ax = axes[0]
    for regime in ["critical", "fixed"]:
        Vs = [r["V_eff"] for r in results[regime]]
        Ks = [r["K"] for r in results[regime]]
        ax.plot(Vs, Ks, marker=REGIME_MARKERS.get(regime, "o"),
                color=REGIME_COLORS[regime], linewidth=lw[regime],
                label=SCHEDULE_NAMES[regime], markersize=5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Effective vocabulary $V$")
    ax.set_ylabel(r"Occupied clusters $K$")
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(mticker.ScalarFormatter())
        axis.get_major_formatter().set_scientific(False)
        axis.set_minor_formatter(mticker.NullFormatter())
    ax.legend(fontsize=8.5, frameon=True, edgecolor="0.80",
              fancybox=False, framealpha=1.0)

    # Panel B: split rate vs V
    ax = axes[1]
    for regime in ["critical", "fixed"]:
        Vs = [r["V_eff"] for r in results[regime]]
        splits = [r["split_rate"] for r in results[regime]]
        ax.plot(Vs, splits, marker=REGIME_MARKERS.get(regime, "o"),
                color=REGIME_COLORS[regime], linewidth=lw[regime],
                label=SCHEDULE_NAMES[regime], markersize=5)

    ax.set_xscale("log")
    ax.set_xlabel(r"Effective vocabulary $V$")
    ax.set_ylabel("Split rate")
    ax.set_ylim(-0.03, 1.0)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.get_major_formatter().set_scientific(False)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.legend(fontsize=8.5, frameon=True, edgecolor="0.80",
              fancybox=False, framealpha=1.0)

    add_panel_labels(axes)
    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def main():
    out = (Path(__file__).resolve().parents[1] / "figures" /
           "fig_4_6_corpus_vocab_growth")
    cache = Path(__file__).resolve().parents[1] / "data" / "fig46_data.json"

    if cache.exists():
        print(f"Loading cached data from {cache}")
        with open(cache) as f:
            results = json.load(f)
        plot_from_data(results, out)
        print("Figure 4.6 complete (from cache).")
        return

    # Run MCMC from scratch
    from dpm_lib import (load_20ng_raw, build_vocab_and_encode,
                         DPMixtureUnigramSampler, compute_metrics)

    doc_counts = [50, 100, 200, 500, 1000, 2000]
    V_cap, min_count, M = 50000, 2, 0.5
    iters, burnin = 500, 250
    c_critical, eta_fixed, seed = 5.0, 0.5, 42

    texts = load_20ng_raw(subset="all")
    np.random.default_rng(seed).shuffle(texts)

    results = {"critical": [], "fixed": []}

    for n_docs in doc_counts:
        for label, eta_func in [("critical", lambda V: c_critical / V),
                                ("fixed", lambda V: eta_fixed)]:
            docs_ids, vocab = build_vocab_and_encode(
                texts[:n_docs], V=V_cap, max_docs=n_docs,
                min_count=min_count, rng_seed=seed)
            V_eff = len(vocab)
            eta_val = eta_func(V_eff)

            print(f"docs={n_docs:5d}  V_eff={V_eff:5d}  "
                  f"regime={label:8s}  eta_V={eta_val:.6f}")

            flat = [w for doc in docs_ids for w in doc]
            sampler = DPMixtureUnigramSampler(flat, V=V_eff, M=M,
                                              alpha_V=eta_val, seed=seed)
            final_metrics = [None]
            def cb(s, fm=final_metrics):
                fm[0] = compute_metrics(s.get_cluster_word_counts(), V_eff)
                return fm[0]

            sampler.run(iters=iters, burn=burnin, thin=50, callback=cb)
            if final_metrics[0] is None:
                final_metrics[0] = compute_metrics(
                    sampler.get_cluster_word_counts(), V_eff)

            m = {"V_eff": V_eff, "n_tokens": len(flat),
                 "n_unique": len(set(flat)), "K": final_metrics[0]["K"],
                 "split_rate": final_metrics[0]["split_rate"],
                 "purity": final_metrics[0]["purity"]}
            results[label].append(m)
            print(f"  -> K={m['K']:.0f}, split={m['split_rate']:.4f}")

    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "fig46_data.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_from_data(results, out)
    print("Figure 4.6 complete.")


if __name__ == "__main__":
    main()
