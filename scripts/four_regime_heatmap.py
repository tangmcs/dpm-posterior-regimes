#!/usr/bin/env python3
"""
Figure 4.3 — Four-regime word-cluster heatmap.

2x2 panel showing final cluster structure under each regime:
    Sparse   : near-diagonal (one word per cluster)
    Critical : balanced semantic blocks
    Fixed    : few mega-clusters (prior dominates)
    Dense    : uniform mixing

Reads final checkpoint pickles from data/checkpoints/.
"""

import sys
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from notation import SCHEDULE_NAMES_SHORT, CODE_TO_THESIS
from plotting import thesis_style, save_figure, REGIME_COLORS, add_panel_labels


def global_word_freqs(clusters):
    """Total token count per word ID across all clusters."""
    freqs = defaultdict(int)
    for wc in clusters.values():
        for w, c in wc.items():
            freqs[w] += c
    return freqs


def select_clusters(regime, clusters, display_words, max_clusters):
    """Select clusters to display. For sparse, pick those containing the
    displayed words so the diagonal structure is visible."""
    if regime in ("sparsity", "sparse"):
        relevant = set()
        for w in display_words:
            for cid, wc in clusters.items():
                if w in wc:
                    relevant.add(cid)
        ids = sorted(relevant,
                     key=lambda c: sum(clusters[c].values()), reverse=True)
    else:
        ids = sorted(clusters.keys(),
                     key=lambda c: sum(clusters[c].values()), reverse=True)
    return ids[:max_clusters]


def main():
    thesis_style()
    plt.rcParams.update({"axes.grid": False})

    data_dir = Path(__file__).resolve().parents[1] / "data"
    ckpt_dir = data_dir / "checkpoints"

    regimes = ["sparsity", "coherence", "fixed", "dense"]
    titles = {"sparsity": "Sparse", "coherence": "Critical",
              "fixed": "Fixed", "dense": "Dense"}
    max_words, max_clusters = 25, 30

    # Determine common word set across all regimes
    all_word_freqs = defaultdict(int)
    checkpoint_data = {}

    for regime in regimes:
        pkl_path = ckpt_dir / f"{regime}_final_checkpoint.pkl"
        if not pkl_path.exists():
            print(f"  No data for {regime}")
            continue
        try:
            with open(pkl_path, "rb") as f:
                ckpt = pickle.load(f)
        except Exception as e:
            print(f"  Warning: {pkl_path.name}: {e}")
            continue
        checkpoint_data[regime] = ckpt["clusters"]
        for wc in ckpt["clusters"].values():
            for w, c in wc.items():
                all_word_freqs[w] += c

    common_words = sorted(all_word_freqs.keys(),
                          key=lambda w: all_word_freqs[w],
                          reverse=True)[:max_words]
    print(f"Common word set: {len(common_words)} words")

    # Resolve word labels from vocab
    vocab_map = {}
    data_pkl = data_dir / "exact_data.pkl"
    if data_pkl.exists():
        with open(data_pkl, "rb") as f:
            d = pickle.load(f)
        vocab_map = {i: w for i, w in enumerate(d["vocab"])}
    word_labels = [vocab_map.get(w, str(w)) for w in common_words]

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes_flat = axes.flatten()
    last_im = None

    for idx, regime in enumerate(regimes):
        ax = axes_flat[idx]
        if regime not in checkpoint_data:
            ax.text(0.5, 0.5, f"No data for {regime}",
                    transform=ax.transAxes, ha="center", va="center")
            continue

        clusters = checkpoint_data[regime]
        K = len(clusters)
        wfreqs = global_word_freqs(clusters)
        cluster_ids = select_clusters(regime, clusters, common_words,
                                      max_clusters)

        matrix = np.zeros((len(common_words), len(cluster_ids)))
        for i, w in enumerate(common_words):
            for j, cid in enumerate(cluster_ids):
                if w in clusters.get(cid, {}):
                    matrix[i, j] = clusters[cid][w]

        gfreqs = np.array([wfreqs.get(w, 1) for w in common_words],
                          dtype=float).reshape(-1, 1)
        matrix_norm = matrix / gfreqs

        im = ax.imshow(matrix_norm, aspect="auto", cmap="YlOrRd",
                       vmin=0, vmax=1)
        last_im = im
        ax.set_title(f"{titles[regime]}  ($K = {K}$)", fontsize=11)
        ax.set_xlabel(f"Cluster index (showing {len(cluster_ids)} of {K})",
                      fontsize=8.5)
        ax.set_yticks(range(len(word_labels)))
        ax.set_yticklabels(word_labels, fontsize=7.5)

    # Shared colorbar
    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("Fraction of word tokens in displayed clusters", fontsize=9)

    add_panel_labels(axes_flat)
    fig.tight_layout(rect=[0, 0, 0.88, 1.0])

    out = (Path(__file__).resolve().parents[1] / "figures" /
           "fig_4_3_four_regime_heatmap")
    save_figure(fig, out)
    plt.close(fig)
    print("Figure 4.3 complete.")


if __name__ == "__main__":
    main()
