"""The four analyses behind the commands: summary, flaky, compare and power."""

from __future__ import annotations

import random
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from eval_noise import stats
from eval_noise.model import (
    InputError,
    Trial,
    agent_role,
    by_agent,
    by_task,
    resolve_agent,
    valid_rewards_by_task,
)

DEFAULT_GAPS = (0.02, 0.05, 0.10)
DEFAULT_TRIAL_COUNTS = (1, 2, 3, 5, 10)
_TOLERANCE = 1e-9


def _rng(seed: int, *parts: str) -> random.Random:
    """A generator per analysis and agent, so adding an agent changes nothing else."""
    return random.Random(":".join([str(seed), *parts]))


def _ks(max_k: int) -> list[int]:
    return [k for k in range(1, max_k + 1) if k <= 5 or k % 5 == 0 or k == max_k]


# summary ------------------------------------------------------------------------------


@dataclass
class AgentSummary:
    agent: str
    role: str | None
    tasks: int
    scored_tasks: int
    trials: int
    valid_trials: int
    invalid_trials: int
    mean: float | None
    ci: tuple[float, float] | None
    mean_invalid_as_zero: float | None
    trials_per_task: int | None
    pass_at_k: dict[int, float]
    invalid_causes: dict[str, int]
    errors: dict[str, int]


@dataclass
class Summary:
    agents: list[AgentSummary]
    alpha: float
    resamples: int
    seed: int
    pass_threshold: float


def summarize(
    trials: Sequence[Trial],
    *,
    alpha: float = 0.05,
    resamples: int = 10_000,
    seed: int = 0,
    pass_threshold: float = 1.0,
) -> Summary:
    agents = []
    for agent, group in by_agent(trials).items():
        rewards = valid_rewards_by_task(group)
        valid = [t for t in group if t.counted]
        total = sum(sum(values) for values in rewards.values())
        mean = total / len(valid) if valid else None
        ci = None
        if rewards:
            ci = stats.cluster_bootstrap_ci(
                [sum(v) for v in rewards.values()],
                [len(v) for v in rewards.values()],
                resamples,
                alpha,
                _rng(seed, "summary", agent),
            )
        per_task = min((len(v) for v in rewards.values()), default=None)
        repeats = max((len(v) for v in rewards.values()), default=0) >= 2
        pass_k: dict[int, float] = {}
        if per_task is not None and repeats:
            counts = [(len(v), sum(1 for r in v if r >= pass_threshold)) for v in rewards.values()]
            pass_k = {k: stats.mean_pass_at_k(counts, k) for k in _ks(per_task)}
        causes = Counter(_invalid_cause(t) for t in group if not t.counted)
        errors = Counter(t.error for t in group if t.error)
        agents.append(
            AgentSummary(
                agent=agent,
                role=agent_role(agent),
                tasks=len(by_task(group)),
                scored_tasks=len(rewards),
                trials=len(group),
                valid_trials=len(valid),
                invalid_trials=len(group) - len(valid),
                mean=mean,
                ci=ci,
                mean_invalid_as_zero=total / len(group) if group else None,
                trials_per_task=per_task,
                pass_at_k=pass_k,
                invalid_causes=dict(sorted(causes.items())),
                errors=dict(sorted(errors.items())),
            )
        )
    return Summary(agents, alpha, resamples, seed, pass_threshold)


def _invalid_cause(trial: Trial) -> str:
    if trial.error:
        return trial.error
    return "no reward" if trial.reward is None else "marked invalid"


# flaky --------------------------------------------------------------------------------


@dataclass
class TaskFinding:
    task: str
    agent: str
    kind: str
    passed: int
    trials: int
    invalid: int
    rewards: list[float]


@dataclass
class AgentFlakiness:
    agent: str
    role: str | None
    tasks: int
    tasks_with_repeats: int
    flaky_tasks: int


@dataclass
class FlakyReport:
    findings: list[TaskFinding]
    agents: list[AgentFlakiness]
    pass_threshold: float


KIND_TEXT = {
    "flaky": "repeated trials disagree",
    "oracle-fails": "oracle never passes: task broken",
    "oracle-flaky": "oracle passes only sometimes: task flaky",
    "oracle-unverified": "oracle has no valid trial",
    "null-passes": "passes without any work",
}


def find_flaky(trials: Sequence[Trial], *, pass_threshold: float = 1.0) -> FlakyReport:
    findings: list[TaskFinding] = []
    agents: list[AgentFlakiness] = []
    for agent, group in by_agent(trials).items():
        role = agent_role(agent)
        repeats = 0
        flaky = 0
        for task, task_trials in by_task(group).items():
            rewards = [t.reward for t in task_trials if t.counted and t.reward is not None]
            invalid = len(task_trials) - len(rewards)
            passed = sum(1 for r in rewards if r >= pass_threshold)
            disagree = len(rewards) >= 2 and max(rewards) - min(rewards) > _TOLERANCE
            repeats += len(rewards) >= 2
            flaky += disagree
            kind = None
            if role == "oracle":
                if not rewards:
                    kind = "oracle-unverified"
                elif passed == 0:
                    kind = "oracle-fails"
                elif passed < len(rewards):
                    kind = "oracle-flaky"
            elif role == "null":
                if any(r > _TOLERANCE for r in rewards):
                    kind = "null-passes"
            elif disagree:
                kind = "flaky"
            if kind:
                findings.append(
                    TaskFinding(task, agent, kind, passed, len(rewards), invalid, rewards)
                )
        agents.append(AgentFlakiness(agent, role, len(by_task(group)), repeats, flaky))
    findings.sort(key=lambda f: (f.task, f.agent))
    return FlakyReport(findings, agents, pass_threshold)


# compare ------------------------------------------------------------------------------


@dataclass
class Comparison:
    a: str
    b: str
    shared_tasks: int
    only_a: list[str]
    only_b: list[str]
    mean_a: float
    mean_b: float
    difference: float
    ci: tuple[float, float]
    p_value: float
    p_method: str
    a_wins: int
    b_wins: int
    ties: int
    detectable: float | None
    tasks_for_gap: int | None
    verdict: str
    message: str
    alpha: float
    resamples: int
    seed: int


def compare(
    trials: Sequence[Trial],
    a: str,
    b: str,
    *,
    alpha: float = 0.05,
    resamples: int = 10_000,
    seed: int = 0,
) -> Comparison:
    groups = by_agent(trials)
    labels = list(groups)
    a = resolve_agent(a, labels)
    b = resolve_agent(b, labels)
    if a == b:
        raise InputError(f"--a and --b both name {a}; compare two different agents")
    rewards_a = valid_rewards_by_task(groups[a])
    rewards_b = valid_rewards_by_task(groups[b])
    shared = sorted(set(rewards_a) & set(rewards_b))
    if not shared:
        raise InputError(f"{a} and {b} have no task with a valid trial in common")
    scores_a = [statistics.fmean(rewards_a[t]) for t in shared]
    scores_b = [statistics.fmean(rewards_b[t]) for t in shared]
    diffs = [x - y for x, y in zip(scores_a, scores_b, strict=True)]
    difference = statistics.fmean(diffs)
    ci = stats.bootstrap_mean_ci(diffs, resamples, alpha, _rng(seed, "compare", a, b, "ci"))
    test = stats.sign_flip_test(diffs, resamples, _rng(seed, "compare", a, b, "test"))
    a_wins = sum(1 for d in diffs if d > _TOLERANCE)
    b_wins = sum(1 for d in diffs if d < -_TOLERANCE)
    detectable = None
    needed = None
    if len(diffs) >= 2:
        variance = statistics.variance(diffs)
        detectable = stats.minimum_detectable_difference(variance, len(diffs), alpha)
        if abs(difference) > _TOLERANCE and variance > 0:
            needed = stats.tasks_needed(variance, abs(difference), alpha)
    verdict, message = _verdict(
        a, b, difference, ci, test.p_value, alpha, len(shared), detectable, needed
    )
    return Comparison(
        a=a,
        b=b,
        shared_tasks=len(shared),
        only_a=sorted(set(rewards_a) - set(rewards_b)),
        only_b=sorted(set(rewards_b) - set(rewards_a)),
        mean_a=statistics.fmean(scores_a),
        mean_b=statistics.fmean(scores_b),
        difference=difference,
        ci=ci,
        p_value=test.p_value,
        p_method=test.method,
        a_wins=a_wins,
        b_wins=b_wins,
        ties=len(diffs) - a_wins - b_wins,
        detectable=detectable,
        tasks_for_gap=needed,
        verdict=verdict,
        message=message,
        alpha=alpha,
        resamples=resamples,
        seed=seed,
    )


def format_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _verdict(
    a: str,
    b: str,
    difference: float,
    ci: tuple[float, float],
    p: float,
    alpha: float,
    tasks: int,
    detectable: float | None,
    needed: int | None,
) -> tuple[str, str]:
    level = f"{100 * (1 - alpha):g}%"
    interval = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
    excludes_zero = ci[0] > 0 or ci[1] < 0
    significant = p < alpha
    if excludes_zero and significant:
        winner, loser = (a, b) if difference > 0 else (b, a)
        return (
            "a" if difference > 0 else "b",
            f"{winner} is better than {loser}: the {level} CI of A - B {interval} excludes 0 "
            f"and p {format_p(p)}.",
        )
    if excludes_zero or significant:
        return (
            "borderline",
            f"Borderline: the {level} CI of A - B is {interval} and p {format_p(p)}; the two "
            "tests disagree. Treat the gap as unconfirmed and add tasks or trials.",
        )
    message = (
        f"The gap is within noise at this sample size: the {level} CI {interval} includes 0 "
        f"and p {format_p(p)}."
    )
    if detectable is not None:
        message += (
            f" With {tasks} shared tasks, only a true gap of about {detectable:.3f} or more "
            "would be detected reliably (80% power)."
        )
    if needed is not None and needed > tasks:
        message += (
            f" Confirming a gap of {abs(difference):.3f} would take about {needed} tasks "
            "with the same number of trials per task."
        )
    return "noise", message


# power --------------------------------------------------------------------------------


@dataclass
class TrialsOption:
    trials: int
    detectable: float


@dataclass
class GapOption:
    gap: float
    tasks: int


@dataclass
class PowerAnalysis:
    model: str
    agent: str | None
    tasks: int
    trials: int
    alpha: float
    power: float
    correlation: float
    rate: float | None
    icc: float | None
    between: float
    within: float
    variance: float
    detectable: float
    by_trials: list[TrialsOption]
    tasks_for_gap: list[GapOption]
    observed: dict[str, float | int | None] | None = None
    notes: list[str] = field(default_factory=list)


def power_from_rate(
    *,
    tasks: int,
    trials: int,
    rate: float,
    icc: float = 0.0,
    correlation: float = 0.0,
    alpha: float = 0.05,
    power: float = 0.8,
    gaps: Sequence[float] = (),
) -> PowerAnalysis:
    """Binomial model: every trial passes with probability ``rate``.

    The trial variance ``rate * (1 - rate)`` is split into a between-task share
    ``icc`` and a within-task share ``1 - icc``. With ``icc = 0`` every trial is an
    independent coin flip.
    """
    total = rate * (1 - rate)
    notes = []
    if icc == 0:
        notes.append(
            "With --icc 0 every trial is independent, so K trials per task count as much "
            "as K times as many tasks. On real benchmarks some tasks always pass and others "
            "always fail, which makes extra trials worth less. Use --from with real results, "
            "or set --icc."
        )
    return _power(
        model="binomial",
        agent=None,
        between=icc * total,
        within=(1 - icc) * total,
        tasks=tasks,
        trials=trials,
        correlation=correlation,
        alpha=alpha,
        power=power,
        gaps=gaps,
        rate=rate,
        icc=icc,
        notes=notes,
    )


def power_from_data(
    trials: Sequence[Trial],
    agent: str | None,
    *,
    tasks: int | None = None,
    trials_per_task: int | None = None,
    correlation: float = 0.0,
    alpha: float = 0.05,
    power: float = 0.8,
    gaps: Sequence[float] = (),
) -> PowerAnalysis:
    """Estimate the variance components from one agent's results."""
    groups = by_agent(trials)
    labels = [label for label in groups if agent_role(label) is None] or list(groups)
    if agent is None:
        if len(labels) != 1:
            raise InputError(
                "the results hold several agents; choose one with --agent "
                f"(agents: {', '.join(labels)})"
            )
        agent = labels[0]
    else:
        agent = resolve_agent(agent, list(groups))
    rewards = valid_rewards_by_task(groups[agent])
    if len(rewards) < 2:
        raise InputError(f"{agent} needs valid trials on at least two tasks")
    components = stats.variance_components(list(rewards.values()))
    notes = []
    within = components.within
    if within is None:
        within = 0.0
        notes.append(
            "Every task has one valid trial, so within-task and between-task variance "
            "cannot be told apart. All of it is treated as between-task, so extra trials "
            "show no benefit here; run some tasks more than once to measure it."
        )
    observed_trials = round(components.trials / components.tasks)
    valid_rewards = [r for values in rewards.values() for r in values]
    observed = {
        "tasks": components.tasks,
        "trials": components.trials,
        "trials_per_task": components.trials / components.tasks,
        "mean": statistics.fmean(valid_rewards),
        "between_task_variance": components.between,
        "within_task_variance": components.within,
        "icc": components.icc,
    }
    return _power(
        model="data",
        agent=agent,
        between=components.between,
        within=within,
        tasks=tasks or components.tasks,
        trials=trials_per_task or max(1, observed_trials),
        correlation=correlation,
        alpha=alpha,
        power=power,
        gaps=gaps,
        rate=None,
        icc=components.icc,
        notes=notes,
        observed=observed,
    )


def _power(
    *,
    model: str,
    agent: str | None,
    between: float,
    within: float,
    tasks: int,
    trials: int,
    correlation: float,
    alpha: float,
    power: float,
    gaps: Sequence[float],
    rate: float | None,
    icc: float | None,
    notes: list[str],
    observed: dict[str, float | int | None] | None = None,
) -> PowerAnalysis:
    def variance(k: int) -> float:
        return stats.paired_difference_variance(between, within, k, correlation)

    detectable = stats.minimum_detectable_difference(variance(trials), tasks, alpha, power)
    counts = sorted({*DEFAULT_TRIAL_COUNTS, trials})
    by_trials = [
        TrialsOption(k, stats.minimum_detectable_difference(variance(k), tasks, alpha, power))
        for k in counts
    ]
    tasks_for_gap = [
        GapOption(gap, stats.tasks_needed(variance(trials), gap, alpha, power))
        for gap in (gaps or DEFAULT_GAPS)
    ]
    if correlation == 0:
        notes.append(
            "Assumes the two agents' per-task scores are uncorrelated (--correlation 0). "
            "Agents usually find the same tasks hard, so the real detectable gap of a "
            "paired comparison is often smaller."
        )
    return PowerAnalysis(
        model=model,
        agent=agent,
        tasks=tasks,
        trials=trials,
        alpha=alpha,
        power=power,
        correlation=correlation,
        rate=rate,
        icc=icc,
        between=between,
        within=within,
        variance=variance(trials),
        detectable=detectable,
        by_trials=by_trials,
        tasks_for_gap=tasks_for_gap,
        observed=observed,
        notes=notes,
    )
