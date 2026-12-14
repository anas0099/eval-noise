"""Trial records and the grouping helpers every command shares."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

ORACLE_NAMES = frozenset({"oracle"})
NULL_NAMES = frozenset({"nop", "noop", "null"})
LABEL_SEPARATOR = "__"


class InputError(Exception):
    """Bad input: an unreadable file, a missing column, an unknown agent."""


@dataclass(frozen=True)
class Trial:
    """One attempt of one agent at one task.

    ``valid`` is False when the trial has no reward or its reward must not count
    (Harbor's ``reward_valid``). Invalid trials are left out of the mean, from the
    numerator and the denominator alike.
    """

    agent: str
    task: str
    trial: str
    reward: float | None
    valid: bool
    source: str
    error: str | None = None

    @property
    def counted(self) -> bool:
        return self.valid and self.reward is not None


def agent_role(agent: str) -> str | None:
    """``"oracle"`` or ``"null"`` for the reference and do-nothing agents, else None."""
    base = agent.split(LABEL_SEPARATOR, 1)[0].strip().lower()
    if base in ORACLE_NAMES:
        return "oracle"
    if base in NULL_NAMES:
        return "null"
    return None


def by_agent(trials: Iterable[Trial]) -> dict[str, list[Trial]]:
    """Trials grouped by agent label, agents in sorted order."""
    groups: dict[str, list[Trial]] = defaultdict(list)
    for trial in trials:
        groups[trial.agent].append(trial)
    return {agent: groups[agent] for agent in sorted(groups)}


def by_task(trials: Iterable[Trial]) -> dict[str, list[Trial]]:
    """Trials grouped by task name, tasks in sorted order."""
    groups: dict[str, list[Trial]] = defaultdict(list)
    for trial in trials:
        groups[trial.task].append(trial)
    return {task: groups[task] for task in sorted(groups)}


def valid_rewards_by_task(trials: Iterable[Trial]) -> dict[str, list[float]]:
    """Counted rewards per task. Tasks without a single valid trial are left out."""
    rewards: dict[str, list[float]] = {}
    for task, group in by_task(trials).items():
        values = [t.reward for t in group if t.counted and t.reward is not None]
        if values:
            rewards[task] = values
    return rewards


def resolve_agent(query: str, agents: Sequence[str]) -> str:
    """Find an agent label from what the user typed.

    An exact label wins. Otherwise the query may name just the agent or just the
    model of a ``agent__model`` label, as long as exactly one label matches.
    """
    if query in agents:
        return query
    matches = [
        label
        for label in agents
        if query in label.split(LABEL_SEPARATOR) or label.lower() == query.lower()
    ]
    if len(matches) == 1:
        return matches[0]
    available = ", ".join(agents) or "none"
    if matches:
        raise InputError(f"agent {query!r} is ambiguous: it matches {', '.join(matches)}")
    raise InputError(f"no agent {query!r} in the results (agents: {available})")
