"""summary, flaky, compare and power on fixtures with hand-checked answers."""

from __future__ import annotations

import pytest

from eval_noise import stats
from eval_noise.analysis import (
    compare,
    find_flaky,
    power_from_data,
    power_from_rate,
    summarize,
)
from eval_noise.loaders import load_results
from eval_noise.model import InputError, agent_role

A = "terminus-2__model-a"
B = "terminus-2__model-b"


@pytest.fixture
def two_agents(fixtures):
    return load_results([fixtures / "harbor" / "two-agents"]).trials


def test_summary_of_a_harbor_job(two_agents):
    summary = summarize(two_agents, resamples=500)
    a, b = summary.agents
    assert (a.agent, b.agent) == (A, B)
    # model-a: 11 valid trials with 7 passes; the rate-limited pass does not count.
    assert (a.tasks, a.trials, a.valid_trials, a.invalid_trials) == (4, 12, 11, 1)
    assert a.mean == pytest.approx(7 / 11)
    assert a.mean_invalid_as_zero == pytest.approx(7 / 12)
    assert a.invalid_causes == {"ApiRateLimitError": 1}
    assert a.errors == {"AgentTimeoutError": 1, "ApiRateLimitError": 1}
    # model-b: 5 passes in 11 valid trials; the environment never started once.
    assert b.mean == pytest.approx(5 / 11)
    assert b.mean_invalid_as_zero == pytest.approx(5 / 12)
    assert b.invalid_causes == {"EnvironmentStartTimeoutError": 1}
    assert a.ci is not None
    assert a.ci[0] <= a.mean <= a.ci[1]


def test_summary_pass_at_k(two_agents):
    a = summarize(two_agents, resamples=10).agents[0]
    # Valid trials per task: fix 3/3, parse-logs 2/3, build-cache 0/2, merge-csv 2/3.
    assert a.trials_per_task == 2
    assert a.pass_at_k[1] == pytest.approx((1 + 2 / 3 + 0 + 2 / 3) / 4)
    assert a.pass_at_k[2] == pytest.approx((1 + 1 + 0 + 1) / 4)
    assert set(a.pass_at_k) == {1, 2}


def test_summary_pass_threshold_for_partial_rewards(make_trials):
    trials = make_trials({"x": {"t1": [0.5, 1.0], "t2": [0.5, 0.5]}})
    strict = summarize(trials, resamples=10).agents[0]
    lenient = summarize(trials, resamples=10, pass_threshold=0.5).agents[0]
    assert strict.pass_at_k[1] == pytest.approx(0.25)
    assert lenient.pass_at_k[1] == pytest.approx(1.0)


def test_summary_without_repeats_has_no_pass_at_k(make_trials):
    summary = summarize(make_trials({"x": {"t1": [1.0], "t2": [0.0]}}), resamples=10)
    assert summary.agents[0].pass_at_k == {}


def test_summary_invalid_causes_for_generic_input(fixtures):
    trials = load_results([fixtures / "generic" / "results.csv"]).trials
    alpha, beta = summarize(trials, resamples=10).agents
    assert alpha.invalid_causes == {"marked invalid": 1}
    assert beta.invalid_causes == {"no reward": 1}


def test_summary_agent_without_valid_trials(make_trials):
    agent = summarize(make_trials({"x": {"t1": [None, None]}}), resamples=10).agents[0]
    assert agent.mean is None
    assert agent.ci is None
    assert agent.mean_invalid_as_zero == 0.0
    assert agent.invalid_causes == {"no reward": 2}


def test_summary_is_reproducible(two_agents):
    first = summarize(two_agents, resamples=300, seed=1).agents[0].ci
    assert summarize(two_agents, resamples=300, seed=1).agents[0].ci == first
    assert summarize(two_agents, resamples=300, seed=2).agents[0].ci != first


def test_adding_an_agent_does_not_change_another_agents_interval(two_agents, make_trials):
    alone = summarize(two_agents, resamples=300).agents[0].ci
    extra = make_trials({"zzz": {"t1": [1.0, 0.0]}})
    assert summarize([*two_agents, *extra], resamples=300).agents[0].ci == alone


def test_flaky_tasks(two_agents):
    report = find_flaky(two_agents)
    found = [(f.task, f.agent, f.kind, f.passed, f.trials) for f in report.findings]
    assert found == [
        ("fix-permissions", B, "flaky", 2, 3),
        ("merge-csv", A, "flaky", 2, 3),
        ("parse-logs", A, "flaky", 2, 3),
    ]
    stats_a = report.agents[0]
    assert (stats_a.tasks, stats_a.tasks_with_repeats, stats_a.flaky_tasks) == (4, 4, 2)


def test_flaky_oracle_and_nop(fixtures):
    trials = load_results([fixtures / "harbor" / "oracle-nop"]).trials
    found = {(f.agent, f.task): f.kind for f in find_flaky(trials).findings}
    assert found == {
        ("oracle", "build-cache"): "oracle-fails",
        ("oracle", "parse-logs"): "oracle-flaky",
        ("oracle", "dns-zone-check"): "oracle-unverified",
        ("nop", "merge-csv"): "null-passes",
    }


def test_flaky_partial_rewards_and_null_names(make_trials):
    trials = make_trials(
        {
            "x": {"t1": [0.5, 0.5], "t2": [0.5, 0.75]},
            "null": {"t1": [0.0], "t2": [0.25]},
        }
    )
    found = {(f.agent, f.task): f.kind for f in find_flaky(trials).findings}
    assert found == {("x", "t2"): "flaky", ("null", "t2"): "null-passes"}


def test_agent_roles():
    assert agent_role("oracle") == "oracle"
    assert agent_role("nop") == "null"
    assert agent_role("Null") == "null"
    assert agent_role("terminus-2__model-a") is None


def test_compare_hand_checked(two_agents):
    c = compare(two_agents, "model-a", "model-b", resamples=500)
    # Task scores: A = 1, 2/3, 0, 2/3 and B = 2/3, 0, 0, 1 (build, fix, merge, parse sorted).
    assert (c.a, c.b, c.shared_tasks) == (A, B, 4)
    assert c.difference == pytest.approx((1 / 3 + 2 / 3 + 0 - 1 / 3) / 4)
    assert (c.a_wins, c.b_wins, c.ties) == (2, 1, 1)
    # Non-zero differences 1/3, 2/3, -1/3: 6 of the 8 sign patterns are as extreme.
    assert c.p_method == "exact"
    assert c.p_value == pytest.approx(6 / 8)
    assert c.ci[0] < c.difference < c.ci[1]
    assert c.verdict == "noise"
    assert "within noise" in c.message


def test_compare_clearly_different_agents(make_trials):
    tasks = {f"t{i}": [1.0, 1.0] for i in range(30)}
    weak = {f"t{i}": [0.0, 1.0 if i % 5 == 0 else 0.0] for i in range(30)}
    trials = make_trials({"strong": tasks, "weak": weak})
    c = compare(trials, "strong", "weak", resamples=2000)
    assert c.verdict == "a"
    assert c.message.startswith("strong is better than weak")
    assert c.p_value < 0.001
    flipped = compare(trials, "weak", "strong", resamples=2000)
    assert flipped.verdict == "b"
    assert flipped.message.startswith("strong is better than weak")


def test_compare_identical_agents(make_trials):
    same = {f"t{i}": [1.0 if i % 2 else 0.0] for i in range(20)}
    c = compare(make_trials({"x": same, "y": same}), "x", "y", resamples=200)
    assert c.p_value == 1.0
    assert c.ci == (0.0, 0.0)
    assert c.verdict == "noise"
    assert c.tasks_for_gap is None


def test_compare_borderline_when_the_tests_disagree(make_trials):
    trials = make_trials({"x": {"t1": [1.0], "t2": [1.0]}, "y": {"t1": [0.0], "t2": [0.0]}})
    c = compare(trials, "x", "y", resamples=200)
    # Two tasks can never reach p < 0.05 (exact p = 0.5), yet every bootstrap draw is +1.
    assert c.ci == (1.0, 1.0)
    assert c.p_value == 0.5
    assert c.verdict == "borderline"


def test_compare_leaves_out_unshared_tasks(make_trials):
    trials = make_trials(
        {"x": {"t1": [1.0], "t2": [1.0], "t3": [None]}, "y": {"t1": [0.0], "t3": [1.0]}}
    )
    c = compare(trials, "x", "y", resamples=50)
    assert c.shared_tasks == 1
    assert (c.only_a, c.only_b) == (["t2"], ["t3"])


def test_compare_errors(two_agents, make_trials):
    with pytest.raises(InputError, match="both name"):
        compare(two_agents, "model-a", A)
    with pytest.raises(InputError, match="no agent"):
        compare(two_agents, "model-a", "model-z")
    disjoint = make_trials({"x": {"t1": [1.0]}, "y": {"t2": [1.0]}})
    with pytest.raises(InputError, match="no task with a valid trial in common"):
        compare(disjoint, "x", "y")


def test_power_from_rate_hand_computed():
    p = power_from_rate(tasks=100, trials=1, rate=0.5)
    assert p.variance == pytest.approx(0.5)
    assert p.detectable == pytest.approx(0.198101, abs=1e-6)
    by_trials = {o.trials: o.detectable for o in p.by_trials}
    assert by_trials[1] == p.detectable
    assert by_trials[5] < p.detectable
    assert [o.gap for o in p.tasks_for_gap] == [0.02, 0.05, 0.10]
    # (2.801585 / 0.05)^2 * 0.5 = 1569.8, rounded up.
    assert p.tasks_for_gap[1].tasks == 1570


def test_power_icc_one_makes_repeats_useless():
    p = power_from_rate(tasks=50, trials=1, rate=0.3, icc=1.0)
    values = {round(o.detectable, 12) for o in p.by_trials}
    assert len(values) == 1


def test_power_correlation_lowers_the_detectable_gap():
    base = power_from_rate(tasks=50, trials=3, rate=0.4, icc=0.6)
    paired = power_from_rate(tasks=50, trials=3, rate=0.4, icc=0.6, correlation=0.7)
    assert paired.detectable < base.detectable
    assert any("--correlation 0" in note for note in base.notes)
    assert not any("--correlation 0" in note for note in paired.notes)


def test_power_custom_gaps():
    p = power_from_rate(tasks=30, trials=3, rate=0.5, gaps=[0.1])
    assert [(o.gap, o.tasks) for o in p.tasks_for_gap] == [
        (0.1, stats.tasks_needed(p.variance, 0.1))
    ]


def test_power_from_data(make_trials):
    groups = {"t1": [1.0, 1.0], "t2": [0.0, 0.0], "t3": [1.0, 0.0]}
    p = power_from_data(make_trials({"x": groups}), None)
    assert p.agent == "x"
    assert (p.tasks, p.trials) == (3, 2)
    assert p.within == pytest.approx(1 / 6)
    assert p.between == pytest.approx(1 / 6)
    assert p.observed is not None
    assert p.observed["icc"] == pytest.approx(0.5)
    expected = stats.minimum_detectable_difference(2 * (1 / 6) + 2 * (1 / 6) / 2, 3)
    assert p.detectable == pytest.approx(expected)
    bigger = power_from_data(make_trials({"x": groups}), "x", tasks=300, trials_per_task=5)
    assert (bigger.tasks, bigger.trials) == (300, 5)


def test_power_from_data_with_single_trials(make_trials):
    p = power_from_data(make_trials({"x": {"t1": [1.0], "t2": [0.0], "t3": [1.0]}}), "x")
    assert p.within == 0.0
    assert any("cannot be told apart" in note for note in p.notes)


def test_power_from_data_picks_the_only_real_agent(make_trials):
    trials = make_trials(
        {"oracle": {"t1": [1.0], "t2": [1.0]}, "x": {"t1": [1.0, 0.0], "t2": [0.0, 0.0]}}
    )
    assert power_from_data(trials, None).agent == "x"


def test_power_from_data_errors(two_agents, make_trials):
    with pytest.raises(InputError, match="choose one with --agent"):
        power_from_data(two_agents, None)
    with pytest.raises(InputError, match="at least two tasks"):
        power_from_data(make_trials({"x": {"t1": [1.0, 0.0]}}), "x")
