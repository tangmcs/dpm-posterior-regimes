"""
Thesis-quality matplotlib defaults and helpers.

Call ``thesis_style()`` once at the top of every plotting script
to ensure uniform appearance across all Chapter 4 figures.
"""

from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path


# --------------- Regime colours (colour-blind safe) ---------------
REGIME_COLORS = {
    "sparse":   "#2E86AB",   # blue
    "critical": "#A23B72",   # purple
    "fixed":    "#F18F01",   # orange
    "dense":    "#C73E1D",   # red
}

REGIME_MARKERS = {
    "sparse":   "o",
    "critical": "s",
    "fixed":    "^",
    "dense":    "D",
}

REGIME_LINESTYLES = {
    "sparse":   "-",
    "critical": "--",
    "fixed":    "-.",
    "dense":    ":",
}


def thesis_style() -> None:
    """Apply publication-quality matplotlib defaults (serif, LaTeX-ready)."""
    mpl.rcParams.update({
        # Fonts
        "font.family":        "serif",
        "font.serif":         ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
        "text.usetex":        False,       # set True if LaTeX is available
        "mathtext.fontset":   "cm",
        # Sizes (Nature-style single column ~3.5 in)
        "font.size":          10,
        "axes.labelsize":     11,
        "axes.titlesize":     12,
        "xtick.labelsize":    9,
        "ytick.labelsize":    9,
        "legend.fontsize":    9,
        "figure.titlesize":   13,
        # Lines
        "axes.linewidth":     0.8,
        "lines.linewidth":    1.5,
        "lines.markersize":   4,
        # PDF / PS embedding
        "pdf.fonttype":       42,
        "ps.fonttype":        42,
        # Grid
        "axes.grid":          True,
        "grid.alpha":         0.3,
        "grid.linestyle":     "--",
    })


def save_figure(fig, path: str | Path, formats=("pdf", "png"), dpi: int = 300) -> None:
    """
    Save *fig* as both PDF (vector) and PNG (raster).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    path : str or Path
        Base path **without** extension (e.g. ``figures/fig_4_1``).
    formats : tuple of str
        File extensions to write.
    dpi : int
        Raster resolution.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        fig.savefig(out, format=fmt, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {out}")


def regime_color(name: str) -> str:
    """Return hex colour for a regime name (tolerant of aliases)."""
    aliases = {"sparsity": "sparse", "coherence": "critical"}
    return REGIME_COLORS[aliases.get(name, name)]


def add_panel_labels(axes, x: float = -0.12, y: float = 1.06) -> None:
    """Add (A), (B), (C), … labels to a list of axes."""
    for i, ax in enumerate(axes):
        ax.text(x, y, f"({chr(65 + i)})", transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top")
