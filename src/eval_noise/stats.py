"""The statistics, in plain Python.

Every random procedure takes a ``random.Random`` so results are reproducible from a
seed. Nothing here knows about agents or files.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

# Exact sign-flip enumeration is used up to this many non-zero differences (4096
# sign patterns); above it the test samples random sign patterns.
EXACT_PERMUTATION_LIMIT = 12
_TOLERANCE = 1e-12


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one task with ``c`` passing trials out of ``n``.

    The estimator of Chen et al. (2021): ``1 - C(n - c, k) / C(n, k)``, the chance
    that a random draw of ``k`` of the ``n`` trials, without replacement, contains at
    least one pass.
    """
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean_pass_at_k(counts: Sequence[tuple[int, int]], k: int) -> float:
    """pass@k averaged over tasks, given ``(n, c)`` per task."""
    return sum(pass_at_k(n, c, k) for n, c in counts) / len(counts)


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Quantile with linear interpolation between order statistics."""
    if not sorted_values:
        raise ValueError("quantile of an empty sequence")
    position = q * (len(sorted_values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def percentile_interval(samples: list[float], alpha: float) -> tuple[float, float]:
    samples.sort()
    return quantile(samples, alpha / 2), quantile(samples, 1 - alpha / 2)


def cluster_bootstrap_ci(
    sums: Sequence[float],
    counts: Sequence[int],
    resamples: int,
    alpha: float,
    rng: random.Random,
) -> tuple[float, float]:
    """Percentile CI for ``sum(sums) / sum(counts)``, resampling whole clusters.

    Each cluster is a task: ``sums[i]`` is the total reward of its trials and
    ``counts[i]`` the number of trials. Resampling tasks (not trials) keeps the
    trials of a task together, so the interval reflects how much the score would
    move on a different draw of tasks.
    """
    n = len(sums)
    if n == 0 or len(counts) != n:
        raise ValueError("need one count per cluster and at least one cluster")
    indices = range(n)
    sum_of = list(sums).__getitem__
    count_of = list(counts).__getitem__
    samples = []
    for _ in range(resamples):
        draw = rng.choices(indices, k=n)
        samples.append(sum(map(sum_of, draw)) / sum(map(count_of, draw)))
    return percentile_interval(samples, alpha)


def bootstrap_mean_ci(
    values: Sequence[float], resamples: int, alpha: float, rng: random.Random
) -> tuple[float, float]:
    """Percentile CI for the mean of ``values`` (for example paired differences)."""
    n = len(values)
    if n == 0:
        raise ValueError("bootstrap of an empty sequence")
    stats = [sum(rng.choices(values, k=n)) / n for _ in range(resamples)]
    return percentile_interval(stats, alpha)


@dataclass(frozen=True)
class PermutationTest:
    p_value: float
    method: str  # "exact" or "sampled"
    patterns: int


def sign_flip_test(
    differences: Sequence[float], resamples: int, rng: random.Random
) -> PermutationTest:
    """Two-sided paired permutation test of "the mean difference is zero".

    Under the null hypothesis the two agents are exchangeable on every task, so
    each difference is as likely to have the opposite sign. The p-value is the
    share of sign patterns whose mean is at least as far from zero as the observed
    one. Small cases are enumerated exactly. Sampled p-values count the observed
    pattern too, so they are never zero.
    """
    nonzero = [d for d in differences if abs(d) > _TOLERANCE]
    if not nonzero:
        return PermutationTest(1.0, "exact", 1)
    observed = abs(sum(nonzero)) - _TOLERANCE * len(nonzero)
    magnitudes = [abs(d) for d in nonzero]
    if len(nonzero) <= EXACT_PERMUTATION_LIMIT:
        hits = 0
        total = 0
        for signs in itertools.product((1.0, -1.0), repeat=len(magnitudes)):
            total += 1
            if abs(sum(s * m for s, m in zip(signs, magnitudes, strict=True))) >= observed:
                hits += 1
        return PermutationTest(hits / total, "exact", total)
    hits = 0
    for _ in range(resamples):
        flipped = sum(m if rng.random() < 0.5 else -m for m in magnitudes)
        if abs(flipped) >= observed:
            hits += 1
    return PermutationTest((hits + 1) / (resamples + 1), "sampled", resamples)


@dataclass(frozen=True)
class VarianceComponents:
    """Between-task and within-task variance of per-trial rewards."""

    between: float
    within: float | None  # None when no task has two trials
    tasks: int
    trials: int

    @property
    def icc(self) -> float | None:
        """Share of the variance that sits between tasks."""
        if self.within is None:
            return None
        total = self.between + self.within
        return self.between / total if total > 0 else None


def variance_components(groups: Sequence[Sequence[float]]) -> VarianceComponents:
    """One-way random-effects ANOVA estimates (method of moments).

    ``groups`` holds the rewards of each task. ``within`` is the pooled variance of
    trials around their task mean; ``between`` is the variance of the true task
    means, estimated as ``(MSB - MSW) / n0`` and clipped at zero. With one trial per
    task the two cannot be separated, so all variance is reported as between-task.
    """
    groups = [list(g) for g in groups if len(g) > 0]
    tasks = len(groups)
    if tasks < 2:
        raise ValueError("need at least two tasks with a valid trial")
    trials = sum(len(g) for g in groups)
    grand = sum(sum(g) for g in groups) / trials
    means = [sum(g) / len(g) for g in groups]
    ss_between = sum(len(g) * (m - grand) ** 2 for g, m in zip(groups, means, strict=True))
    ms_between = ss_between / (tasks - 1)
    df_within = trials - tasks
    if df_within == 0:
        return VarianceComponents(ms_between, None, tasks, trials)
    ss_within = sum((y - m) ** 2 for g, m in zip(groups, means, strict=True) for y in g)
    ms_within = ss_within / df_within
    n0 = (trials - sum(len(g) ** 2 for g in groups) / trials) / (tasks - 1)
    between = max(0.0, (ms_between - ms_within) / n0)
    return VarianceComponents(between, ms_within, tasks, trials)


def z_value(probability: float) -> float:
    return NormalDist().inv_cdf(probability)


def paired_difference_variance(
    between: float, within: float, trials: int, correlation: float = 0.0
) -> float:
    """Variance of one task's score difference between two agents.

    Each agent's task score is a mean of ``trials`` trials, so its variance is
    ``between + within / trials``. The true task scores of the two agents are
    correlated (``correlation``) because they share the task's difficulty; trial
    noise is independent. Both agents are assumed to have the same components.
    """
    return 2 * (1 - correlation) * between + 2 * within / trials


def minimum_detectable_difference(
    variance: float, tasks: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest true gap a two-sided paired z-test detects with the given power.

    Normal approximation: ``(z[1 - alpha/2] + z[power]) * sqrt(variance / tasks)``.
    """
    return (z_value(1 - alpha / 2) + z_value(power)) * math.sqrt(variance / tasks)


def tasks_needed(variance: float, gap: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Smallest number of tasks for which the detectable gap is at most ``gap``."""
    if gap <= 0:
        raise ValueError("gap must be positive")
    z = z_value(1 - alpha / 2) + z_value(power)
    return max(1, math.ceil((z * z * variance) / (gap * gap) - 1e-9))
