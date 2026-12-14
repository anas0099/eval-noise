from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from eval_noise.cli import main
from eval_noise.model import Trial

from helpers import FIXTURES


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def cli(capsys: pytest.CaptureFixture[str]) -> Callable[..., tuple[int, str, str]]:
    """Run ``evn`` in-process and return (exit code, stdout, stderr)."""

    def run(*args: str | Path) -> tuple[int, str, str]:
        try:
            code = main([str(a) for a in args])
        except SystemExit as exc:  # argparse usage errors
            code = int(exc.code or 0)
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return run


@pytest.fixture
def make_trials() -> Callable[..., list[Trial]]:
    """Build trials from ``{agent: {task: [reward, ...]}}``; None means an invalid trial."""

    def build(table: dict[str, dict[str, list[float | None]]]) -> list[Trial]:
        trials = []
        for agent, tasks in table.items():
            for task, rewards in tasks.items():
                for i, reward in enumerate(rewards):
                    trials.append(
                        Trial(
                            agent=agent,
                            task=task,
                            trial=str(i),
                            reward=reward,
                            valid=reward is not None,
                            source="test",
                        )
                    )
        return trials

    return build
