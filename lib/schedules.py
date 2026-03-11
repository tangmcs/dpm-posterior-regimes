"""
eta_V(V) schedule functions for the four asymptotic regimes.

Thesis notation:
    sparse   : eta_V = c_s / V^2          (V * eta_V -> 0)
    critical : eta_V = c  / V             (V * eta_V -> c, non-degenerate)
    fixed    : eta_V = eta_0              (V * eta_V -> inf)
    dense    : eta_V = log(V)             (eta_V -> inf)
"""

from __future__ import annotations
import math


def eta_V(schedule: str, V: int, **kwargs) -> float:
    """
    Compute eta_V for a given schedule and vocabulary size.

    Parameters
    ----------
    schedule : str
        One of 'sparse', 'critical', 'fixed', 'dense'.
    V : int
        Vocabulary size (must be >= 1).
    **kwargs :
        Schedule-specific parameters:
          sparse  : c_s  (default 1.0)
          critical: c    (default 1.0)
          fixed   : eta_0 (default 0.5)
          dense   : (no extra params; uses log V)

    Returns
    -------
    float
        The eta_V value.
    """
    V = max(1, int(V))
    schedule = schedule.lower()

    if schedule == "sparse":
        c_s = float(kwargs.get("c_s", 1.0))
        return c_s / (V * V)

    if schedule == "critical":
        c = float(kwargs.get("c", 1.0))
        return c / V

    if schedule == "fixed":
        eta_0 = float(kwargs.get("eta_0", 0.5))
        return eta_0

    if schedule == "dense":
        return math.log(max(2, V))

    raise ValueError(f"Unknown schedule '{schedule}'. "
                     f"Choose from: sparse, critical, fixed, dense.")


def V_times_eta(schedule: str, V: int, **kwargs) -> float:
    """Return V * eta_V (useful for diagnostics)."""
    return V * eta_V(schedule, V, **kwargs)
