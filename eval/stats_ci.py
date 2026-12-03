"""Small, dependency-free confidence-interval helpers shared by the eval scripts.

Only the Python standard library is used, so every script in ``eval/`` runs on a
clean Python >= 3.9 install.

Functions
---------
wilson_ci(k, n, conf=0.95)
    Wilson score interval for a binomial proportion k/n.
bootstrap_ci(values, stat=mean, n_boot=10000, conf=0.95, seed=0)
    Percentile bootstrap interval for any statistic of a sample.
"""
from __future__ import annotations

import math
import random
from statistics import NormalDist, fmean
from typing import Callable, Sequence


def _z(conf: float) -> float:
    return NormalDist().inv_cdf(0.5 + conf / 2.0)


def wilson_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion.

    Args:
        k: number of successes (e.g. exact matches).
        n: number of trials. ``n == 0`` returns ``(nan, nan)``.
        conf: confidence level, default 0.95.

    Returns:
        ``(low, high)`` as fractions in [0, 1].
    """
    if n <= 0:
        return (math.nan, math.nan)
    z = _z(conf)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] = fmean,
    n_boot: int = 10000,
    conf: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for ``stat(values)``.

    Resamples ``values`` with replacement ``n_boot`` times using a private
    ``random.Random(seed)``, so results are reproducible and independent of
    global random state.

    Args:
        values: per-sample values (e.g. per-image CER).
        stat: statistic to compute on each resample (default: mean).
        n_boot: number of bootstrap resamples.
        conf: confidence level, default 0.95.
        seed: RNG seed.

    Returns:
        ``(low, high)``; ``(nan, nan)`` for an empty sample.
    """
    vals = list(values)
    if not vals:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    n = len(vals)
    boots = sorted(stat([vals[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    alpha = (1 - conf) / 2
    lo = boots[int(math.floor(alpha * (n_boot - 1)))]
    hi = boots[int(math.ceil((1 - alpha) * (n_boot - 1)))]
    return (lo, hi)


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100]) of an already sorted list."""
    if not sorted_vals:
        return math.nan
    pos = (len(sorted_vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)
