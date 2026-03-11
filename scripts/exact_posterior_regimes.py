#!/usr/bin/env python3
"""
Figure 4.1 — Exact posterior validation across four eta_V regimes.

Uses a toy corpus x = [a, a, b, b] and enumerates all 15 set partitions
(Bell number B(4) = 15) to compute exact posteriors as V varies.

Panels:
  (A) Sparse:   Pi_V(C_word | x) vs V           -> 1
  (B) Critical: Pi_V(S_coh  | x) vs V           -> stable
  (C) Fixed:    Pi_V(C1|x) / Pi_V(C2|x) vs V   -> prior ratio
  (D) Dense:    d_TV(Pi_V, Pi_prior) vs V        -> 0

Loads from cached fig41_data.json when available.
"""

import sys
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from notation import SCHEDULE_NAMES, THEOREM_REFS, PARTITION_NAMES
from schedules import eta_V as compute_eta_V
from plotting import thesis_style, save_figure, REGIME_COLORS, add_panel_labels


# --- Partition enumeration ---

def enumerate_partitions(n):
    if n == 0:
        yield []
        return
    def _generate(idx, z, max_label):
        if idx == n:
            yield tuple(z)
            return
        for label in range(max_label + 2):
            z[idx] = label
            yield from _generate(idx + 1, z, max(max_label, label))
    yield from _generate(0, [0] * n, -1)


def partition_to_clusters(z, x):
    clusters = {}
    for i, cid in enumerate(z):
        if cid not in clusters:
            clusters[cid] = {}
        clusters[cid][x[i]] = clusters[cid].get(x[i], 0) + 1
    return clusters


# --- Exact posterior ---

def log_crp_prior(z, M):
    n = len(z)
    sizes = list(Counter(z).values())
    K = len(sizes)
    log_p = K * np.log(M)
    for s in sizes:
        log_p += gammaln(s)
    log_p -= gammaln(M + n) - gammaln(M)
    return log_p


def log_likelihood(z, x, V, eta):
    clusters = partition_to_clusters(z, x)
    V_eta = V * eta
    log_L = 0.0
    for counts in clusters.values():
        N_h = sum(counts.values())
        log_L += gammaln(V_eta) - gammaln(V_eta + N_h)
        for n_hw in counts.values():
            log_L += gammaln(eta + n_hw) - gammaln(eta)
    return log_L


def compute_exact_posterior(partitions, x, V, eta, M):
    log_unnorm = np.array([
        log_crp_prior(z, M) + log_likelihood(z, x, V, eta)
        for z in partitions
    ])
    log_Z = np.logaddexp.reduce(log_unnorm)
    return np.exp(log_unnorm - log_Z)


def crp_prior_probs(partitions, M):
    log_p = np.array([log_crp_prior(z, M) for z in partitions])
    return np.exp(log_p - np.logaddexp.reduce(log_p))


# --- Partition classification ---

def is_C_word(z, x):
    """True if each cluster contains exactly one word type."""
    word_clusters = defaultdict(set)
    for i, w in enumerate(x):
        word_clusters[w].add(z[i])
    cluster_words = defaultdict(set)
    for w, cs in word_clusters.items():
        if len(cs) != 1:
            return False
        for c in cs:
            cluster_words[c].add(w)
    return all(len(ws) == 1 for ws in cluster_words.values())


def is_S_coh(z, x):
    """True if no word type is split across clusters."""
    word_clusters = defaultdict(set)
    for i, w in enumerate(x):
        word_clusters[w].add(z[i])
    return all(len(cs) == 1 for cs in word_clusters.values())


# --- Plotting ---

def plot_from_data(data, out_path):
    thesis_style()
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.15,
                         "grid.linewidth": 0.5})

    V_range = np.array(data["V_range"])
    P_cword = np.array(data["P_C_word_sparse"])
    P_scoh = np.array(data["P_S_coh_critical"])
    post_ratio = np.array(data["posterior_ratio_fixed"])
    d_tv = np.array(data["d_TV_dense"])
    prior_ratio = data["prior_ratio_C1_C2"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes_flat = axes.flatten()

    # (A) Sparse: P(C_word | x) -> 1
    ax = axes_flat[0]
    ax.plot(V_range, P_cword, color=REGIME_COLORS["sparse"], linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel(r"$V$")
    ax.set_ylabel(r"$\Pi_V(\mathcal{C}_{\mathrm{word}} \mid x)$")
    ax.set_ylim(-0.05, 1.05)
    ax.text(0.95, 0.08, r"$\eta_V = c_s / V^2$", transform=ax.transAxes,
            fontsize=9, ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75",
                      alpha=0.9))

    # (B) Critical: P(S_coh | x) -> stable
    ax = axes_flat[1]
    ax.plot(V_range, P_scoh, color=REGIME_COLORS["critical"], linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel(r"$V$")
    ax.set_ylabel(r"$\Pi_V(\mathcal{S}_{\mathrm{coh}} \mid x)$")
    ax.set_ylim(-0.05, 1.05)
    ax.text(0.95, 0.08, r"$\eta_V = c / V$", transform=ax.transAxes,
            fontsize=9, ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75",
                      alpha=0.9))

    # (C) Fixed: posterior ratio -> prior ratio
    ax = axes_flat[2]
    ax.plot(V_range, post_ratio, color=REGIME_COLORS["fixed"], linewidth=2,
            label="Posterior ratio")
    ax.axhline(prior_ratio, color="0.3", ls="--", lw=1.0,
               label=f"Prior ratio = {prior_ratio:.4f}", alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"$V$")
    ax.set_ylabel(r"$\Pi_V(C_1 \mid x) \,/\, \Pi_V(C_2 \mid x)$")
    ax.legend(fontsize=8, loc="upper right", frameon=True,
              edgecolor="0.80", fancybox=False, framealpha=1.0)
    ax.text(0.95, 0.40, r"$\eta_V = \eta_0$", transform=ax.transAxes,
            fontsize=9, ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75",
                      alpha=0.9))

    # (D) Dense: d_TV -> 0
    ax = axes_flat[3]
    ax.plot(V_range, d_tv, color=REGIME_COLORS["dense"], linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel(r"$V$")
    ax.set_ylabel(r"$d_{\mathrm{TV}}(\Pi_V(\cdot \mid x),\, \Pi)$")
    ax.set_ylim(bottom=0)
    ax.text(0.95, 0.85, r"$\eta_V = \log V$", transform=ax.transAxes,
            fontsize=9, ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75",
                      alpha=0.9))

    add_panel_labels(axes_flat)
    for a in axes_flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def main():
    out = (Path(__file__).resolve().parents[1] / "figures" /
           "fig_4_1_exact_theorem_validation")
    cache = Path(__file__).resolve().parents[1] / "data" / "fig41_data.json"

    if cache.exists():
        print(f"Loading cached data from {cache}")
        with open(cache) as f:
            data = json.load(f)
        plot_from_data(data, out)
        print("Figure 4.1 complete (from cache).")
        return

    # Compute from scratch
    x = [0, 0, 1, 1]
    n = len(x)
    M = 1.0

    partitions = list(enumerate_partitions(n))
    print(f"Enumerated {len(partitions)} partitions of {n} tokens")

    c_word_mask = np.array([is_C_word(z, x) for z in partitions])
    s_coh_mask = np.array([is_S_coh(z, x) for z in partitions])

    idx_word = [i for i, z in enumerate(partitions) if z == (0, 0, 1, 1)][0]
    idx_merged = [i for i, z in enumerate(partitions) if z == (0, 0, 0, 0)][0]
    prior_probs = crp_prior_probs(partitions, M)
    prior_ratio = prior_probs[idx_word] / prior_probs[idx_merged]

    V_range = np.unique(np.logspace(1, 6, 80).astype(int))

    P_cword, P_scoh, post_ratio, d_tv = [], [], [], []

    for V in V_range:
        for regime, storage in [("sparse", P_cword), ("critical", P_scoh),
                                ("fixed", post_ratio), ("dense", d_tv)]:
            eta = compute_eta_V(regime, int(V), c_s=1.0, c=1.0, eta_0=0.5)
            post = compute_exact_posterior(partitions, x, int(V), eta, M)

            if regime == "sparse":
                storage.append(float(post[c_word_mask].sum()))
            elif regime == "critical":
                storage.append(float(post[s_coh_mask].sum()))
            elif regime == "fixed":
                storage.append(float(post[idx_word] / max(post[idx_merged], 1e-300)))
            elif regime == "dense":
                prior = crp_prior_probs(partitions, M)
                storage.append(float(0.5 * np.sum(np.abs(post - prior))))

    data = {
        "V_range": [int(v) for v in V_range],
        "P_C_word_sparse": P_cword,
        "P_S_coh_critical": P_scoh,
        "posterior_ratio_fixed": post_ratio,
        "d_TV_dense": d_tv,
        "prior_ratio_C1_C2": float(prior_ratio),
        "M": M, "x": x, "n_partitions": len(partitions),
    }

    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "fig41_data.json", "w") as f:
        json.dump(data, f, indent=2)

    plot_from_data(data, out)
    print("Figure 4.1 complete.")


if __name__ == "__main__":
    main()
