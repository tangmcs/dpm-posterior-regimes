"""
Metrics for evaluating DPM clustering quality.

Provides split_rate, purity, S_coh membership test, and
summary statistics used across Chapter 4 figures.
"""

from __future__ import annotations
from typing import Dict
import numpy as np


def split_rate(cluster_word_counts: Dict[int, Dict[int, int]]) -> float:
    """
    Fraction of unique word types that appear in more than one cluster.

    Returns 0.0 when every word lives in exactly one cluster (C_word).
    """
    word_cluster_count: Dict[int, int] = {}
    for counts in cluster_word_counts.values():
        for w in counts:
            if counts[w] > 0:
                word_cluster_count[w] = word_cluster_count.get(w, 0) + 1
    if not word_cluster_count:
        return 0.0
    return sum(1 for v in word_cluster_count.values() if v > 1) / len(word_cluster_count)


def purity(cluster_word_counts: Dict[int, Dict[int, int]]) -> float:
    """
    Average dominant-word share per cluster.

    A purity of 1.0 means every cluster is a single-word cluster.
    """
    purities = []
    for counts in cluster_word_counts.values():
        N = sum(counts.values())
        if N > 0:
            purities.append(max(counts.values()) / N)
    return float(np.mean(purities)) if purities else 0.0


def is_C_word(cluster_word_counts: Dict[int, Dict[int, int]]) -> bool:
    """
    Test whether the partition is in C_word:
    every cluster contains tokens of exactly one word type.
    """
    for counts in cluster_word_counts.values():
        non_zero = [w for w, c in counts.items() if c > 0]
        if len(non_zero) > 1:
            return False
    return True


def is_S_coh(cluster_word_counts: Dict[int, Dict[int, int]]) -> bool:
    """
    Test membership in S_coh: x_i = x_j => c_i = c_j.
    Equivalently, no word type is split across multiple clusters.
    """
    return split_rate(cluster_word_counts) == 0.0


def K_over_unique_words(cluster_word_counts: Dict[int, Dict[int, int]]) -> float:
    """Ratio K / |unique words|.  Near 1.0 in C_word."""
    K = len(cluster_word_counts)
    all_words = set()
    for counts in cluster_word_counts.values():
        all_words.update(w for w, c in counts.items() if c > 0)
    V_obs = len(all_words)
    return K / V_obs if V_obs > 0 else 0.0


def largest_cluster_proportion(cluster_word_counts: Dict[int, Dict[int, int]]) -> float:
    """Fraction of total tokens in the largest cluster (mega-cluster detector)."""
    sizes = [sum(counts.values()) for counts in cluster_word_counts.values()]
    total = sum(sizes)
    return max(sizes) / total if total > 0 else 0.0


def summary_metrics(cluster_word_counts: Dict[int, Dict[int, int]], V: int) -> dict:
    """Compute all metrics in one call and return a flat dict."""
    sr = split_rate(cluster_word_counts)
    return {
        "K":                     len(cluster_word_counts),
        "split_rate":            sr,
        "no_split":              1.0 if sr == 0.0 else 0.0,
        "purity":                purity(cluster_word_counts),
        "is_C_word":             is_C_word(cluster_word_counts),
        "is_S_coh":              is_S_coh(cluster_word_counts),
        "K_over_V":              K_over_unique_words(cluster_word_counts),
        "largest_cluster_prop":  largest_cluster_proportion(cluster_word_counts),
    }
