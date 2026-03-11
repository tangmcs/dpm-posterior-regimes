# Chapter 4 — Reproducibility Code

Code for reproducing all empirical results in Chapter 4: *Posterior Behaviour
of the DPM of Unigrams under Four Asymptotic Regimes*.

## Setup

Python 3.10+ is required. Install dependencies with:

```bash
pip install -r requirements.txt
```

The 20 Newsgroups corpus is fetched automatically by scikit-learn on first use.

## Directory Layout

```
code/
├── lib/                          Core library
│   ├── dpm_lib.py                  Collapsed Gibbs sampler, data I/O
│   ├── schedules.py                eta_V(V) schedule definitions
│   ├── metrics.py                  Clustering quality metrics
│   ├── notation.py                 Thesis notation constants
│   └── plotting.py                 Matplotlib style for thesis figures
│
├── scripts/                      Runnable scripts
│   ├── run_regime_sampler.py       Gibbs sampler (generates checkpoint data)
│   ├── exact_posterior_regimes.py  Figure 4.1
│   ├── gibbs_sparse_traces.py     Figure 4.2
│   ├── four_regime_heatmap.py     Figure 4.3
│   ├── critical_c_sweep.py        Figure 4.4
│   ├── dense_likelihood_flatness.py  Figure 4.5
│   └── vocab_growth_study.py      Figure 4.6
│
├── data/                         Cached intermediate results
└── figures/                      Output (PDF + PNG)
```

## Reproducing the Figures

### From cached data (fast, under 5 minutes)

The `data/` directory includes all intermediate results, so figures can be
regenerated without re-running the sampler:

```bash
python scripts/exact_posterior_regimes.py       # Fig 4.1
python scripts/gibbs_sparse_traces.py           # Fig 4.2
python scripts/four_regime_heatmap.py           # Fig 4.3
python scripts/dense_likelihood_flatness.py     # Fig 4.5
python scripts/vocab_growth_study.py            # Fig 4.6
```

Figure 4.4 (critical c-sweep) requires running MCMC unless `data/fig44_data.json`
already exists.

### From scratch

**Step 1.** Run the Gibbs sampler for each regime. Each run takes 4–8 hours
on 16 cores.

```bash
python scripts/run_regime_sampler.py --regime sparsity
python scripts/run_regime_sampler.py --regime coherence
python scripts/run_regime_sampler.py --regime fixed
python scripts/run_regime_sampler.py --regime dense
```

**Step 2.** Generate all figures using the commands listed above.

## Sampler Parameters

The four regimes share a common corpus and sampler configuration:

| Parameter       | Value                                    |
|-----------------|------------------------------------------|
| Corpus          | 20 Newsgroups (all categories)           |
| Documents       | 100 (randomly sampled, seed = 42)        |
| Vocabulary      | V = 2,340 (top by frequency, min_count = 2) |
| Tokens          | n = 12,505                               |
| CRP concentration | M = 0.5                                |
| Gibbs sweeps    | 5,000                                    |
| Initialization  | Random assignment into K = 200 clusters  |

Each regime uses a different scaling of the Dirichlet base parameter:

| Regime   | eta_V          | V * eta_V |
|----------|----------------|-----------|
| Sparse   | 1 / V^2        | 4.27e-4   |
| Critical | 5 / V          | 5.0       |
| Fixed    | 1.0            | 2,340     |
| Dense    | log(V) = 7.76  | 18,148    |

Run `python scripts/run_regime_sampler.py --help` for the full list of
command-line options.
