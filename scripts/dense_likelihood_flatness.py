#!/usr/bin/env python3
"""
Figure 4.5 — Dense-regime likelihood flatness.

Shows that under the dense regime (eta_V = log V), the log-likelihood
surface becomes flat across random partitions as V grows, confirming
that the data contributes no signal beyond the CRP prior.

(A) Relative std of log L(C) (%) vs V.
(B) Absolute std of log L(C) vs V (log scale).
"""

import sys
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from notation import SCHEDULE_NAMES
from schedules import eta_V as compute_eta_V
from plotting import (thesis_style, save_figure, REGIME_COLORS,
                      REGIME_MARKERS, add_panel_labels)


def compute_log_marginal_likelihood(z, x, V, alpha_V):
    """Log Dirichlet-multinomial marginal likelihood."""
    cwc = defaultdict(lambda: defaultdict(int))
    csizes = defaultdict(int)
    for i in range(len(x)):
        cwc[z[i]][x[i]] += 1
        csizes[z[i]] += 1

    V_alpha = V * alpha_V
    log_L = 0.0
    for cid, wc in cwc.items():
        N_h = csizes[cid]
        log_L += gammaln(V_alpha) - gammaln(V_alpha + N_h)
        for n_hw in wc.values():
            log_L += gammaln(alpha_V + n_hw) - gammaln(alpha_V)
    return log_L


def random_partition(n, K_target, rng):
    z = rng.integers(0, K_target, size=n)
    unique = np.unique(z)
    mapping = {old: new for new, old in enumerate(unique)}
    return np.array([mapping[zi] for zi in z])


def main():
    thesis_style()

    import pickle
    data_path = Path(__file__).resolve().parents[1] / "data" / "exact_data.pkl"
    if not data_path.exists():
        print(f"ERROR: {data_path} not found.")
        sys.exit(1)

    with open(data_path, "rb") as f:
        data = pickle.load(f)

    x_full = np.array([w for doc in data["docs_ids"] for w in doc])
    V_real = len(data["vocab"])
    n = len(x_full)
    print(f"Data: n={n}, V_real={V_real}")

    # Generate random partitions
    rng = np.random.default_rng(42)
    n_partitions = 200
    K_targets = [5, 10, 20, 50, 100]
    partitions = [random_partition(n, rng.choice(K_targets), rng)
                  for _ in range(n_partitions)]

    # Sweep V values
    V_values = np.array([100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000])
    V_values = V_values[V_values >= V_real]
    if len(V_values) < 3:
        V_values = np.array([V_real, V_real * 2, V_real * 5, V_real * 10,
                             V_real * 50, V_real * 100])

    regimes = ["dense", "fixed", "critical"]
    regime_kw = {"dense": {}, "fixed": {"eta_0": 0.5},
                 "critical": {"c": 5.0}}

    results = {r: {"V": [], "rel_std": [], "mean_logL": [], "std_logL": []}
               for r in regimes}

    for V in V_values:
        V = int(V)
        for regime in regimes:
            eta = compute_eta_V(regime, V, **regime_kw[regime])
            log_Ls = np.array([compute_log_marginal_likelihood(z, x_full, V, eta)
                               for z in partitions])
            mean_ll = np.mean(log_Ls)
            std_ll = np.std(log_Ls)
            rel_std = (std_ll / abs(mean_ll) * 100
                       if abs(mean_ll) > 1e-10 else 0.0)

            results[regime]["V"].append(V)
            results[regime]["rel_std"].append(rel_std)
            results[regime]["mean_logL"].append(float(mean_ll))
            results[regime]["std_logL"].append(float(std_ll))

            print(f"  V={V:6d}  {regime:8s}  rel_std={rel_std:.4f}%  "
                  f"mean={mean_ll:.1f}  std={std_ll:.1f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    for regime in regimes:
        ax.plot(results[regime]["V"], results[regime]["rel_std"],
                marker=REGIME_MARKERS.get(regime, "o"),
                color=REGIME_COLORS[regime], linewidth=1.8,
                label=SCHEDULE_NAMES[regime], markersize=5)
    ax.set_xscale("log")
    ax.set_xlabel(r"$V$")
    ax.set_ylabel("Relative std of $\\log L(C)$  (%)")
    ax.set_title("Relative likelihood spread", fontsize=11)
    ax.text(0.95, 0.95, f"$n = {n}$, {n_partitions} random partitions",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    ax = axes[1]
    for regime in regimes:
        ax.plot(results[regime]["V"], results[regime]["std_logL"],
                marker=REGIME_MARKERS.get(regime, "o"),
                color=REGIME_COLORS[regime], linewidth=1.8,
                label=SCHEDULE_NAMES[regime], markersize=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$V$")
    ax.set_ylabel(r"$\mathrm{Std}(\log L(C))$")
    ax.set_title("Absolute likelihood spread", fontsize=11)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))

    add_panel_labels(axes)
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    out = (Path(__file__).resolve().parents[1] / "figures" /
           "fig_4_5_dense_likelihood_flatness")
    save_figure(fig, out)

    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "fig45_data.json", "w") as f:
        json.dump(results, f, indent=2)

    plt.close(fig)
    print("Figure 4.5 complete.")


if __name__ == "__main__":
    main()
