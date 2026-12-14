"""The statistics against known values, brute force and simulation."""

from __future__ import annotations

import itertools
import math
import random
import statistics

import pytest

from eval_noise import stats


@pytest.mark.parametrize("n", range(1, 8))
def test_pass_at_k_matches_enumeration(n):
    for c in range(n + 1):
        outcomes = [1] * c + [0] * (n - c)
        for k in range(1, n + 1):
            draws = list(itertools.combinations(outcomes, k))
            expected = sum(1 for draw in draws if any(draw)) / len(draws)
            assert stats.pass_at_k(n, c, k) == pytest.approx(expected, abs=1e-12)


def test_pass_at_k_known_values():
    assert stats.pass_at_k(3, 1, 1) == pytest.approx(1 / 3)
    assert stats.pass_at_k(3, 1, 2) == pytest.approx(2 / 3)
    assert stats.pass_at_k(5, 0, 5) == 0.0
    assert stats.pass_at_k(5, 5, 1) == 1.0
    assert stats.pass_at_k(10, 3, 8) == 1.0  # fewer than 8 failures: every draw passes


def test_pass_at_k_is_stable_for_large_n():
    # Chen et al.'s numerically stable product form gives the same answer.
    n, c, k = 200, 3, 100
    product = math.prod(1 - k / i for i in range(n - c + 1, n + 1))
    assert stats.pass_at_k(n, c, k) == pytest.approx(1 - product, rel=1e-12)


def test_pass_at_k_rejects_impossible_arguments():
    with pytest.raises(ValueError, match="k <= n"):
        stats.pass_at_k(3, 1, 4)
    with pytest.raises(ValueError, match="c <= n"):
        stats.pass_at_k(3, 4, 1)


def test_mean_pass_at_k_averages_tasks():
    assert stats.mean_pass_at_k([(3, 3), (3, 0)], 2) == pytest.approx(0.5)


def test_quantile_interpolates():
    assert stats.quantile([0.0, 1.0, 2.0, 3.0], 0.5) == 1.5
    assert stats.quantile([0.0, 1.0, 2.0, 3.0], 0.0) == 0.0
    assert stats.quantile([0.0, 1.0, 2.0, 3.0], 1.0) == 3.0
    assert stats.quantile([5.0], 0.3) == 5.0


def _synthetic_benchmark(rng: random.Random, tasks: int, trials: int) -> list[list[float]]:
    """Tasks with pass probabilities uniform on [0, 1]; the true mean is 0.5."""
    groups = []
    for _ in range(tasks):
        p = rng.random()
        groups.append([1.0 if rng.random() < p else 0.0 for _ in range(trials)])
    return groups


def test_cluster_bootstrap_covers_the_true_mean():
    rng = random.Random(12345)
    replicates, covered = 150, 0
    for _ in range(replicates):
        groups = _synthetic_benchmark(rng, tasks=40, trials=3)
        low, high = stats.cluster_bootstrap_ci(
            [sum(g) for g in groups], [len(g) for g in groups], 400, 0.05, rng
        )
        covered += low <= 0.5 <= high
    coverage = covered / replicates
    assert 0.88 <= coverage <= 0.99, coverage


def test_cluster_bootstrap_is_wider_than_a_per_trial_bootstrap():
    # Every task always passes or always fails: three trials add no information, and a
    # bootstrap that treats trials as independent would be far too confident.
    groups = [[1.0, 1.0, 1.0]] * 15 + [[0.0, 0.0, 0.0]] * 15
    clustered = stats.cluster_bootstrap_ci(
        [sum(g) for g in groups], [3] * 30, 2000, 0.05, random.Random(1)
    )
    per_trial = stats.bootstrap_mean_ci(
        [r for g in groups for r in g], 2000, 0.05, random.Random(1)
    )
    assert clustered[1] - clustered[0] > 1.4 * (per_trial[1] - per_trial[0])


def test_bootstrap_is_reproducible_from_the_seed():
    values = [0.1, 0.9, 0.35, 0.72, 0.05, 0.6, 0.44, 0.81, 0.27, 0.66]
    first = stats.bootstrap_mean_ci(values, 500, 0.05, random.Random(3))
    again = stats.bootstrap_mean_ci(values, 500, 0.05, random.Random(3))
    other = stats.bootstrap_mean_ci(values, 500, 0.05, random.Random(4))
    assert first == again
    assert first != other


def test_bootstrap_of_one_cluster_is_degenerate():
    assert stats.cluster_bootstrap_ci([2.0], [3], 50, 0.05, random.Random(0)) == (
        pytest.approx(2 / 3),
        pytest.approx(2 / 3),
    )


def test_sign_flip_identical_agents():
    result = stats.sign_flip_test([0.0] * 20, 1000, random.Random(0))
    assert result.p_value == 1.0


def test_sign_flip_exact_small_cases():
    # Five tasks all favor A: only all-plus and all-minus are as extreme, 2 of 32.
    assert stats.sign_flip_test([1.0] * 5, 1000, random.Random(0)).p_value == pytest.approx(2 / 32)
    # Sums of +-2 +-1 are 3, 1, -1, -3: half are as extreme as the observed 3.
    result = stats.sign_flip_test([2.0, 1.0], 1000, random.Random(0))
    assert result.method == "exact"
    assert result.p_value == pytest.approx(0.5)
    # Opposite differences cancel out: nothing to explain.
    assert stats.sign_flip_test([1.0, -1.0], 1000, random.Random(0)).p_value == 1.0


def test_sign_flip_clearly_different_agents():
    result = stats.sign_flip_test([1.0] * 40, 2000, random.Random(0))
    assert result.method == "sampled"
    assert result.p_value == pytest.approx(1 / 2001)


def test_sign_flip_is_calibrated_under_the_null():
    rng = random.Random(99)
    rejections = 0
    runs = 200
    for _ in range(runs):
        diffs = [rng.choice([-1.0, 0.0, 1.0]) * rng.random() for _ in range(25)]
        rejections += stats.sign_flip_test(diffs, 400, rng).p_value < 0.05
    assert 0.01 <= rejections / runs <= 0.10


def test_variance_components_hand_computed():
    # Task means 1, 0, 0.5; MSW = 0.5 / 3; MSB = 0.5; n0 = 2.
    components = stats.variance_components([[1, 1], [0, 0], [1, 0]])
    assert components.within == pytest.approx(1 / 6)
    assert components.between == pytest.approx((0.5 - 1 / 6) / 2)
    assert components.icc == pytest.approx(0.5)


def test_variance_components_recover_simulated_values():
    rng = random.Random(5)
    groups = [
        [rng.gauss(mu, 1.0) for _ in range(4)] for mu in [rng.gauss(0, 2.0) for _ in range(400)]
    ]
    components = stats.variance_components(groups)
    assert components.between == pytest.approx(4.0, rel=0.2)
    assert components.within == pytest.approx(1.0, rel=0.1)


def test_variance_components_with_one_trial_per_task():
    components = stats.variance_components([[1.0], [0.0], [1.0], [0.0]])
    assert components.within is None
    assert components.icc is None
    assert components.between == pytest.approx(statistics.variance([1, 0, 1, 0]))


def test_minimum_detectable_difference_hand_computed():
    # p = 0.5, 100 tasks, 1 trial: Var(d) = 2 * 0.25 = 0.5, SE = sqrt(0.005) = 0.070711,
    # z[0.975] + z[0.8] = 1.959964 + 0.841621 = 2.801585, so MDE = 0.198101.
    variance = stats.paired_difference_variance(0.0, 0.25, 1)
    assert variance == pytest.approx(0.5)
    assert stats.minimum_detectable_difference(variance, 100) == pytest.approx(0.198101, abs=1e-6)
    # Four trials per task with no between-task variance halve it.
    variance = stats.paired_difference_variance(0.0, 0.25, 4)
    assert stats.minimum_detectable_difference(variance, 100) == pytest.approx(0.099051, abs=1e-6)


def test_tasks_needed_inverts_the_detectable_difference():
    variance = 0.5
    assert stats.tasks_needed(variance, 0.1982) == 100  # MDE at 100 tasks is 0.19810
    assert stats.tasks_needed(variance, 0.1980) == 101
    for tasks in (10, 37, 250):
        gap = stats.minimum_detectable_difference(variance, tasks)
        assert stats.tasks_needed(variance, gap) == tasks


def test_correlation_shrinks_only_the_between_task_part():
    assert stats.paired_difference_variance(0.2, 0.1, 2, correlation=0.5) == pytest.approx(
        2 * 0.5 * 0.2 + 2 * 0.1 / 2
    )
    assert stats.paired_difference_variance(0.2, 0.0, 9, correlation=1.0) == 0.0
