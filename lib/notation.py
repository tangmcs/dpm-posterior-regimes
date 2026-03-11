"""
Thesis notation constants.

Maps internal code names to the notation used in the thesis
(Chapter 3–4). Use these for axis labels, titles, and legends
so every figure is consistent.
"""

# --------------- Schedule (regime) display names ---------------
SCHEDULE_NAMES = {
    "sparse":   r"Sparse ($\eta_V = c_s / V^2$)",
    "critical": r"Critical ($\eta_V = c / V$)",
    "fixed":    r"Fixed ($\eta_V = \eta_0$)",
    "dense":    r"Dense ($\eta_V = \log V$)",
}

SCHEDULE_NAMES_SHORT = {
    "sparse":   "Sparse",
    "critical": "Critical",
    "fixed":    "Fixed",
    "dense":    "Dense",
}

# --------------- Partition-set labels ---------------
PARTITION_NAMES = {
    "C_word": r"$\mathcal{C}_{\mathrm{word}}$",
    "S_coh":  r"$\mathcal{S}_{\mathrm{coh}}$",
}

PARTITION_DESCRIPTIONS = {
    "C_word": "One cluster per unique word type",
    "S_coh":  "Semantically coherent groupings",
}

# --------------- Theorem references ---------------
THEOREM_REFS = {
    "sparse_degeneracy": "Theorem 6",
    "fixed_prior":       "Theorem 7",
}

# --------------- Parameter names (code → thesis) ---------------
PARAM_NAMES = {
    "alpha_V": r"$\eta_V$",
    "M":       r"$M$",
    "V":       r"$V$",
    "K":       r"$K$",
}

# --------------- Code ↔ thesis regime mapping ---------------
# The original codebase uses "coherence"; the thesis uses "critical".
CODE_TO_THESIS = {
    "coherence": "critical",
    "sparsity":  "sparse",
    "fixed":     "fixed",
    "dense":     "dense",
}

THESIS_TO_CODE = {v: k for k, v in CODE_TO_THESIS.items()}
