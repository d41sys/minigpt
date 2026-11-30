"""Paired-difference statistics and pass^k: what a score gap between two runs can support."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Z_ALPHA = 1.959964  # two-sided 5% level of the normal distribution
Z_POWER = 0.841621  # 80% power
METHOD = (
    "normal approximation: mean +/- 1.96 SE; MDE = (1.96 + 0.8416) SE "
    "is the smallest true gap detected with 80% power at the two-sided 5% level"
)


@dataclass(frozen=True)
class PairedDifference:
    """Arm minus baseline over aligned items. `clusters` is None unless clustered SEs were used."""

    mean: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    clusters: int | None
    mde: float
    method: str = METHOD


_Vector = npt.NDArray[np.float64]


def _vector(name: str, values: Sequence[float] | _Vector) -> _Vector:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} has non-finite values")
    return arr


def paired_difference(
    arm: Sequence[float] | _Vector,
    baseline: Sequence[float] | _Vector,
    clusters: Sequence[Hashable] | None = None,
) -> PairedDifference:
    """Mean of `arm - baseline` over aligned items, its standard error and normal 95% CI.

    Without `clusters` the SE is sqrt(s^2 / n) with the sample variance s^2 (ddof=1) of the
    per-item differences, so n >= 2. With `clusters` (one label per item, e.g. the source
    document of several questions) items in a cluster are not independent: the SE is the
    cluster-robust sandwich sqrt(G / (G - 1) * sum_g (sum of centred differences in g)^2) / n
    over G >= 2 clusters. The CI is mean +/- 1.959964 SE; `mde` is the estimated minimum
    detectable effect (1.959964 + 0.841621) * SE (5% two-sided, 80% power, normal approximation).
    Vectors of different length are rejected, never truncated.
    """
    a, b = _vector("arm", arm), _vector("baseline", baseline)
    if a.size != b.size:
        raise ValueError(f"arm has {a.size} items but baseline has {b.size}; they must be aligned")
    n = a.size
    d = a - b
    mean = float(d.mean())
    groups: int | None = None
    if clusters is None:
        if n < 2:
            raise ValueError("need at least 2 items for a standard error")
        se = math.sqrt(float(d.var(ddof=1)) / n)
    else:
        if len(clusters) != n:
            raise ValueError(f"{len(clusters)} cluster ids for {n} items")
        index = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
        groups = len(index)
        if groups < 2:
            raise ValueError("need at least 2 clusters for a standard error")
        sums = np.zeros(groups)
        np.add.at(sums, [index[c] for c in clusters], d - mean)
        se = math.sqrt(groups / (groups - 1) * float((sums**2).sum())) / n
    return PairedDifference(
        mean=mean,
        se=se,
        ci_low=mean - Z_ALPHA * se,
        ci_high=mean + Z_ALPHA * se,
        n=n,
        clusters=groups,
        mde=(Z_ALPHA + Z_POWER) * se,
    )


def pass_all(n: int, c: int, k: int) -> float:
    """Finite-sample pass^k: chance that all `k` of `k` samples drawn without replacement from
    `n` attempts with `c` correct are correct, choose(c, k) / choose(n, k).

    Computed as prod_{i<k} (c - i) / (n - i), so no large binomials appear. Needs
    0 <= c <= n and 1 <= k <= n; it is 0 when c < k.
    """
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    result = 1.0
    for i in range(k):
        if c - i <= 0:
            return 0.0
        result *= (c - i) / (n - i)
    return result
