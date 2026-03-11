#!/usr/bin/env python3
"""
Collapsed Gibbs sampler for the DPM of unigrams under four eta_V regimes.

Usage:
    python run_regime_sampler.py --regime sparsity
    python run_regime_sampler.py --regime coherence
    python run_regime_sampler.py --regime fixed
    python run_regime_sampler.py --regime dense

Writes metrics CSV and final checkpoint pickle to ../data/checkpoints/,
in the format expected by the plotting scripts.
"""

import argparse
import csv
import pickle
import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from dpm_lib import (
    load_20ng_raw, build_vocab_and_encode, schedule_alphaV,
    DPMixtureUnigramSampler, compute_metrics,
)


class DPMSamplerRandomInit(DPMixtureUnigramSampler):
    """Extends the base sampler with random K-cluster initialisation."""

    def init_random(self, initial_K=200):
        """Randomly assign every token to one of initial_K clusters."""
        self.clusters = {}
        self.sizes = {}
        self._active_set = set()
        self.z = np.full(self.n, -1, dtype=np.int64)
        self.next_cid = 0

        rng = np.random.RandomState(42)
        for i in range(self.n):
            cid = int(rng.randint(0, initial_K))
            if cid not in self.clusters:
                self.clusters[cid] = {}
                self.sizes[cid] = 0
                self._active_set.add(cid)
                if cid >= self.next_cid:
                    self.next_cid = cid + 1
            self.z[i] = cid
            w = int(self.x[i])
            self.clusters[cid][w] = self.clusters[cid].get(w, 0) + 1
            self.sizes[cid] += 1

        empty = [c for c in list(self._active_set) if self.sizes.get(c, 0) == 0]
        for c in empty:
            self._active_set.discard(c)
            self.clusters.pop(c, None)
            self.sizes.pop(c, None)

        return len(self._active_set)


def main():
    parser = argparse.ArgumentParser(
        description="Run collapsed Gibbs sampler for one DPM eta_V regime.")
    parser.add_argument("--regime", required=True,
                        choices=["sparsity", "coherence", "fixed", "dense"])
    parser.add_argument("--num-docs", type=int, default=100)
    parser.add_argument("--V-cap", type=int, default=10000,
                        help="vocabulary size cap (top by frequency)")
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--M", type=float, default=0.5,
                        help="CRP concentration parameter")
    parser.add_argument("--initial-K", type=int, default=200)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="c_s for sparsity, eta_0 for fixed")
    parser.add_argument("--alpha-star", type=float, default=5.0,
                        help="c for coherence")
    parser.add_argument("--dense-c", type=float, default=1.0)
    parser.add_argument("--dense-power", type=float, default=1.0)
    args = parser.parse_args()

    regime = args.regime
    data_dir = Path(__file__).resolve().parents[1] / "data" / "checkpoints"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Load and subsample corpus
    print(f"Loading 20 Newsgroups ({args.num_docs} docs) ...")
    docs_raw = load_20ng_raw()
    np.random.seed(args.seed)
    indices = np.random.choice(len(docs_raw), args.num_docs, replace=False)
    docs_raw = [docs_raw[i] for i in indices]

    docs_ids, vocab = build_vocab_and_encode(
        docs_raw, V=args.V_cap, min_count=args.min_count)
    V = len(vocab)
    x = np.concatenate(docs_ids)
    n = len(x)
    print(f"V = {V}, n = {n}")

    with open(data_dir / f"{regime}_data.pkl", "wb") as f:
        pickle.dump({"docs_ids": docs_ids, "vocab": vocab, "x": x}, f)

    # Compute eta_V for this regime
    if regime == "sparsity":
        alpha_V = schedule_alphaV("sparsity", V, alpha=args.alpha)
    elif regime == "coherence":
        alpha_V = schedule_alphaV("coherence", V, alpha_star=args.alpha_star)
    elif regime == "fixed":
        alpha_V = schedule_alphaV("fixed", V, alpha=args.alpha)
    else:
        alpha_V = schedule_alphaV("dense", V, c=args.dense_c, power=args.dense_power)

    M = args.M
    print(f"eta_V = {alpha_V:.2e}, V * eta_V = {V * alpha_V:.4f}, M = {M}")

    # Initialise sampler with random assignments
    sampler = DPMSamplerRandomInit(x, V, M, alpha_V, seed=args.seed)
    K_init = sampler.init_random(initial_K=args.initial_K)
    m0 = compute_metrics(sampler.clusters, V)
    print(f"Initial: K = {K_init}, split_rate = {m0['split_rate']:.4f}")

    # Run Gibbs sweeps with periodic checkpointing
    iters = args.iterations
    ckpt_every = args.checkpoint_interval
    print(f"Running {iters} sweeps ...\n")

    metrics_history = [{"iteration": 0, "K": m0["K"],
                        "split_rate": m0["split_rate"], "time": 0.0}]
    start = time.time()

    for t in range(1, iters + 1):
        sampler.sweep()

        if t % ckpt_every == 0:
            elapsed = time.time() - start
            m = compute_metrics(sampler.clusters, V)
            metrics_history.append({"iteration": t, "K": m["K"],
                                    "split_rate": m["split_rate"],
                                    "time": elapsed})

            with open(data_dir / f"{regime}_checkpoint_{t:05d}.pkl", "wb") as f:
                pickle.dump({"iteration": t,
                             "clusters": sampler.get_cluster_word_counts(),
                             "z": sampler.z.copy(),
                             "metrics": m, "elapsed_time": elapsed}, f)

            avg = elapsed / t
            print(f"  t={t:5d}  K={m['K']:.0f}  split={m['split_rate']:.4f}  "
                  f"({elapsed:.0f}s, ~{(iters - t) * avg:.0f}s left)")

    total = time.time() - start
    final_m = compute_metrics(sampler.clusters, V)

    # Save final checkpoint and metrics CSV
    with open(data_dir / f"{regime}_final_checkpoint.pkl", "wb") as f:
        pickle.dump({"iteration": iters,
                     "clusters": sampler.get_cluster_word_counts(),
                     "z": sampler.z.copy(),
                     "metrics": final_m, "elapsed_time": total}, f)

    with open(data_dir / f"{regime}_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iteration", "K", "split_rate", "time"])
        w.writeheader()
        w.writerows(metrics_history)

    # Save vocab (needed by heatmap script)
    exact_pkl = data_dir.parent / "exact_data.pkl"
    if not exact_pkl.exists():
        with open(exact_pkl, "wb") as f:
            pickle.dump({"vocab": vocab, "docs_ids": docs_ids}, f)

    print(f"\nDone. K: {K_init} -> {final_m['K']:.0f}, "
          f"split_rate: {final_m['split_rate']:.4f}, "
          f"time: {total:.0f}s")


if __name__ == "__main__":
    main()
