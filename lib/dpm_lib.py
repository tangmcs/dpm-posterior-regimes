"""
dpm_lib.py — Collapsed Gibbs sampler for the DPM of unigrams.

Model:
    x_i | theta_i ~ Multinomial(1, theta_i)
    theta_i | P   iid~ P
    P ~ DP(M, G0),   G0 = Dirichlet(eta_V * 1_V)

Predictive distribution for the collapsed sampler:
    existing cluster h:  N_h * (n_hw + eta_V) / (N_h + V * eta_V)
    new cluster:         M / V

The four eta_V(V) regimes:
    critical : eta_V = c / V         V * eta_V -> c
    sparse   : eta_V = c_s / V^2    V * eta_V -> 0
    fixed    : eta_V = eta_0         V * eta_V -> inf
    dense    : eta_V = log(V)        eta_V     -> inf
"""
from __future__ import annotations

import os, re, math, json, time, collections, warnings
from typing import List, Tuple, Dict, Optional


# --------------- Text preprocessing ---------------

TOKEN_RE = re.compile(r"[A-Za-z']+")

DEFAULT_STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been
before being below between both but by can't cannot could couldn't did didn't do does
doesn't doing don't down during each few for from further had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his how
how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
mustn't my myself no nor not of off on once only or other ought our ours ourselves out
over own same shan't she she'd she'll she's should shouldn't so some such than that
that's the their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we we'd we'll
we're we've were weren't what what's when when's where where's which while who who's
whom why why's with won't would wouldn't you you'd you'll you're you've your yours
yourself yourselves
""".split())


def tokenize(text: str, lowercase: bool = True) -> List[str]:
    if lowercase:
        text = text.lower()
    return [m.group(0) for m in TOKEN_RE.finditer(text)]


def preprocess_text(text: str, use_nltk: bool = False,
                    remove_stop: bool = True, stem: bool = False) -> List[str]:
    tok = tokenize(text, lowercase=True)
    sw = DEFAULT_STOPWORDS
    if use_nltk:
        try:
            import nltk
            from nltk.corpus import stopwords as nltk_stopwords
            from nltk.stem import PorterStemmer
            try: nltk.data.find("tokenizers/punkt")
            except LookupError: nltk.download("punkt", quiet=True)
            try: nltk.data.find("corpora/stopwords")
            except LookupError: nltk.download("stopwords", quiet=True)
            sw = set(nltk_stopwords.words("english"))
            if stem:
                ps = PorterStemmer()
                tok = [ps.stem(w) for w in tok]
        except Exception:
            pass
    if remove_stop:
        tok = [w for w in tok if w not in sw]
    return [w for w in tok if w.isalpha()]


# --------------- Dataset loading ---------------

def load_20ng_raw(subset: str = "all",
                  remove=("headers", "footers", "quotes")) -> List[str]:
    from sklearn.datasets import fetch_20newsgroups
    if subset not in ("all", "train", "test"):
        subset = "all"
    return fetch_20newsgroups(subset=subset, remove=remove).data


def load_txt_dir_raw(dir_path: str) -> List[str]:
    texts = []
    for root, _, files in os.walk(dir_path):
        for fn in files:
            if fn.lower().endswith(".txt"):
                with open(os.path.join(root, fn), "r",
                          encoding="utf-8", errors="ignore") as f:
                    texts.append(f.read())
    if not texts:
        raise RuntimeError(f"No .txt files found under: {dir_path}")
    return texts


def build_vocab_and_encode(
    texts: List[str], V: int,
    max_docs: Optional[int] = None,
    max_tokens_per_doc: Optional[int] = None,
    min_count: int = 2,
    use_nltk: bool = False, remove_stop: bool = True,
    stem: bool = False, rng_seed: int = 0,
) -> Tuple[List[List[int]], List[str]]:
    import numpy as np
    rng = np.random.default_rng(rng_seed)

    if max_docs is not None:
        texts = texts[:max_docs]

    docs_tokens = [preprocess_text(t, use_nltk=use_nltk,
                                   remove_stop=remove_stop, stem=stem)
                   for t in texts]

    if max_tokens_per_doc is not None and max_tokens_per_doc > 0:
        for i, toks in enumerate(docs_tokens):
            if len(toks) > max_tokens_per_doc:
                idx = rng.choice(len(toks), size=max_tokens_per_doc, replace=False)
                idx.sort()
                docs_tokens[i] = [toks[k] for k in idx.tolist()]

    from collections import Counter
    freqs = Counter()
    for toks in docs_tokens:
        freqs.update(toks)
    items = [(w, c) for w, c in freqs.items() if c >= min_count]
    items.sort(key=lambda x: (-x[1], x[0]))
    vocab = [w for w, _ in items[:V]]
    vocab_set = set(vocab)
    id_map = {w: i for i, w in enumerate(vocab)}

    docs_ids = [[id_map[w] for w in toks if w in vocab_set]
                for toks in docs_tokens]
    return docs_ids, vocab


# --------------- eta_V(V) schedules ---------------

def schedule_alphaV(name: str, V: int, alpha: float = 0.5,
                    alpha_star: float = 5.0, c: float = 1.0,
                    power: float = 1.0) -> float:
    name = name.lower()
    if name in ("coherence", "critical"):
        return float(alpha_star) / max(1, V)
    if name in ("sparsity", "sparse"):
        return float(alpha) / max(1, V * V)
    if name == "fixed":
        return float(alpha)
    if name == "dense":
        return float(c) * (max(1, V) ** float(power))
    raise ValueError(f"Unknown schedule '{name}'")


# --------------- DPM sampler ---------------

class DPMixtureUnigramSampler:
    """
    Collapsed Gibbs sampler for the DP mixture of unigrams.

    Clusters a flat token stream using CRP concentration M and symmetric
    Dirichlet base measure Dir(eta_V * 1_V).
    """

    def __init__(self, token_ids, V: int, M: float, alpha_V: float,
                 seed: int = 42):
        import numpy as np
        self.rng = np.random.default_rng(seed)
        self.x = np.asarray(token_ids, dtype=np.int64)
        if self.x.ndim != 1:
            raise ValueError("token_ids must be 1-D.")
        self.n = int(self.x.shape[0])
        self.V = int(V)
        self.M = float(M)
        self.alpha_V = float(alpha_V)

        self.clusters: Dict[int, Dict[int, int]] = {}
        self.sizes: Dict[int, int] = {}
        self._active_set: set = set()
        self.next_cid = 0
        self.z = np.full(self.n, -1, dtype=np.int64)
        self._init_single_cluster()

    @property
    def active(self) -> list:
        return sorted(self._active_set)

    def _new_cluster(self) -> int:
        cid = self.next_cid
        self.next_cid += 1
        self.clusters[cid] = {}
        self.sizes[cid] = 0
        self._active_set.add(cid)
        return cid

    def _init_single_cluster(self):
        cid = self._new_cluster()
        for i in range(self.n):
            w = int(self.x[i])
            self.clusters[cid][w] = self.clusters[cid].get(w, 0) + 1
        self.sizes[cid] = self.n
        self.z[:] = cid

    def _remove(self, i: int):
        cid = int(self.z[i])
        if cid < 0:
            return
        w = int(self.x[i])
        self.sizes[cid] -= 1
        cnt = self.clusters[cid].get(w, 0)
        if cnt <= 1:
            self.clusters[cid].pop(w, None)
        else:
            self.clusters[cid][w] = cnt - 1
        if self.sizes[cid] == 0:
            self.clusters.pop(cid, None)
            self.sizes.pop(cid, None)
            self._active_set.discard(cid)
        self.z[i] = -1

    def _add(self, i: int, cid: int):
        if cid not in self.clusters:
            self.clusters[cid] = {}
            self.sizes[cid] = 0
            self._active_set.add(cid)
        w = int(self.x[i])
        self.clusters[cid][w] = self.clusters[cid].get(w, 0) + 1
        self.sizes[cid] += 1
        self.z[i] = cid

    def _sample_one(self, i: int):
        import numpy as np
        w = int(self.x[i])
        self._remove(i)

        active_list = sorted(self._active_set)
        probs = []
        ids = []
        for cid in active_list:
            N_h = self.sizes[cid]
            n_hw = self.clusters[cid].get(w, 0)
            probs.append(N_h * (n_hw + self.alpha_V) / (N_h + self.V * self.alpha_V))
            ids.append(cid)

        # new cluster probability
        probs.append(self.M / max(1, self.V))
        ids.append(-1)

        arr = np.asarray(probs, dtype=np.float64)
        s = arr.sum()
        if not np.isfinite(s) or s <= 0:
            warnings.warn(f"Non-finite probability sum at token {i}. "
                          "Using uniform fallback.")
            arr[:] = 1.0 / len(arr)
        else:
            arr /= s

        choice = int(self.rng.choice(len(ids), p=arr))
        cid = ids[choice]
        if cid == -1:
            cid = self._new_cluster()
        self._add(i, cid)

    def sweep(self):
        import numpy as np
        order = np.arange(self.n, dtype=np.int64)
        self.rng.shuffle(order)
        for i in order:
            self._sample_one(int(i))

    def run(self, iters: int = 200, burn: int = 100, thin: int = 5,
            callback=None):
        last = None
        for t in range(1, iters + 1):
            self.sweep()
            if t > burn and (t - burn) % max(1, thin) == 0:
                if callback is not None:
                    last = callback(self)
        return last if last is not None else {"K": len(self._active_set)}

    def get_cluster_word_counts(self) -> Dict[int, Dict[int, int]]:
        return {cid: dict(c) for cid, c in self.clusters.items()}

    def get_num_clusters(self) -> int:
        return len(self._active_set)


# --------------- Metrics ---------------

def compute_metrics(cluster_word_counts, V: int) -> Dict[str, float]:
    import numpy as np
    K = len(cluster_word_counts)
    if K == 0:
        return {"split_rate": 0.0, "purity": 0.0, "K": 0.0, "no_split": 1.0}

    # split_rate: fraction of word types in >1 cluster
    word_cluster_counts = {}
    for counts in cluster_word_counts.values():
        for w, c in counts.items():
            if c > 0:
                word_cluster_counts[w] = word_cluster_counts.get(w, 0) + 1
    if not word_cluster_counts:
        split_rate = 0.0
    else:
        split_rate = (sum(1 for v in word_cluster_counts.values() if v > 1)
                      / len(word_cluster_counts))

    # purity: average dominant-word share per cluster
    purities = []
    for counts in cluster_word_counts.values():
        N = sum(counts.values())
        if N > 0:
            purities.append(max(counts.values()) / N)
    purity = float(np.mean(purities)) if purities else 0.0

    return {"split_rate": float(split_rate), "purity": float(purity),
            "K": float(K), "no_split": 1.0 if split_rate == 0.0 else 0.0}


def log_data_likelihood(cluster_word_counts, V: int, alpha_V: float) -> float:
    """Collapsed Dirichlet-multinomial marginal (omits CRP prior term)."""
    lg = math.lgamma
    logL = 0.0
    for counts in cluster_word_counts.values():
        N_h = sum(counts.values())
        logL += lg(V * alpha_V) - lg(V * alpha_V + N_h)
        for n_hw in counts.values():
            logL += lg(alpha_V + n_hw) - lg(alpha_V)
    return logL

# backwards-compatible alias
log_marginal_likelihood = log_data_likelihood


# --------------- High-level runner ---------------

def run_experiment(
    regime: str, dataset: str = "20ng", data_dir: Optional[str] = None,
    V: int = 50000, max_docs: Optional[int] = None,
    max_tokens_per_doc: Optional[int] = None, min_count: int = 2,
    alpha0: float = 1.0, gamma: float = 2.0,
    alpha: float = 0.5, alpha_star: float = 5.0,
    dense_c: float = 1.0, dense_power: float = 1.0,
    iterations: int = 200, burnin: int = 100, seed: int = 42,
    use_nltk: bool = False, remove_stop: bool = True,
    stem: bool = False, out_dir: str = "outputs",
) -> Dict[str, float]:
    import numpy as np
    start = time.time()

    if dataset == "20ng":
        texts = load_20ng_raw(subset="all")
    elif dataset == "dir":
        if not data_dir:
            raise ValueError("--data-dir required when dataset='dir'")
        texts = load_txt_dir_raw(data_dir)
    else:
        raise ValueError("dataset must be '20ng' or 'dir'")

    docs_ids, vocab = build_vocab_and_encode(
        texts, V=V, max_docs=max_docs, max_tokens_per_doc=max_tokens_per_doc,
        min_count=min_count, use_nltk=use_nltk, remove_stop=remove_stop,
        stem=stem, rng_seed=seed)
    V_eff = len(vocab)
    id2word = {i: w for i, w in enumerate(vocab)}

    alpha_V = schedule_alphaV(regime, V=V_eff, alpha=alpha,
                              alpha_star=alpha_star, c=dense_c, power=dense_power)
    flat_tokens = [w for doc in docs_ids for w in doc]

    sampler = DPMixtureUnigramSampler(
        flat_tokens, V=V_eff, M=float(alpha0),
        alpha_V=float(alpha_V), seed=seed)

    def cb(samp):
        return compute_metrics(samp.get_cluster_word_counts(), V_eff)

    thin = max(1, (iterations - burnin) // 5) if iterations > burnin else 1
    res = sampler.run(iters=iterations, burn=burnin, thin=thin, callback=cb)

    cwc = sampler.get_cluster_word_counts()
    ll = log_data_likelihood(cwc, V_eff, alpha_V)
    N_tokens = len(flat_tokens)
    perplexity = float(math.exp(-ll / max(1, N_tokens)))

    # Save outputs
    tag = f"{regime}_V{V_eff}_alphaV{alpha_V:.6g}_M{alpha0:.3g}_seed{seed}"
    out_path = os.path.join(out_dir, tag)
    os.makedirs(out_path, exist_ok=True)

    with open(os.path.join(out_path, "vocab.csv"), "w", encoding="utf-8") as f:
        f.write("ID,Word\n")
        for i, w in enumerate(vocab):
            f.write(f"{i},{w}\n")

    with open(os.path.join(out_path, "docs_ids.txt"), "w", encoding="utf-8") as f:
        for doc in docs_ids:
            f.write(" ".join(map(str, doc)) + "\n")

    cluster_words = collections.defaultdict(list)
    for cid, counts in cwc.items():
        for w_id, cnt in counts.items():
            cluster_words[cid].extend([id2word[w_id]] * int(cnt))
    with open(os.path.join(out_path, "clusters_words.txt"), "w",
              encoding="utf-8") as f:
        for cid in sorted(cluster_words.keys()):
            f.write(f"Cluster {cid}: " + ", ".join(cluster_words[cid]) + "\n")

    summary = {
        "regime": regime, "V_eff": V_eff, "alpha_V": float(alpha_V),
        "M": float(alpha0), "iterations": int(iterations),
        "burnin": int(burnin), "perplexity": perplexity,
        "n_docs": int(len(docs_ids)), "n_tokens": int(N_tokens),
        "elapsed_sec": float(time.time() - start), "out_dir": out_path,
    }
    if res is not None:
        summary.update(res)
    with open(os.path.join(out_path, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
