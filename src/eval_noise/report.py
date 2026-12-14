"""Render analysis results as text, Markdown or JSON.

Each command builds one list of blocks (headings, paragraphs, tables, notes). Text
and Markdown render the same blocks, so the two never drift apart.
"""

from __future__ import annotations

import dataclasses
import json
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from eval_noise import __version__
from eval_noise.analysis import (
    KIND_TEXT,
    Comparison,
    FlakyReport,
    PowerAnalysis,
    Summary,
    format_p,
)
from eval_noise.loaders import Loaded
from eval_noise.model import by_agent, by_task

FORMATS = ("text", "json", "markdown")
WIDTH = 100


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]
    right: set[int] = field(default_factory=set)


@dataclass
class Heading:
    text: str


@dataclass
class Para:
    text: str


@dataclass
class Notes:
    items: list[str]


Block = Table | Heading | Para | Notes


def render(
    command: str,
    result: Any,
    fmt: str,
    *,
    loaded: Loaded | None = None,
    settings: dict[str, Any] | None = None,
) -> str:
    if fmt == "json":
        payload: dict[str, Any] = {
            "tool": "eval-noise",
            "version": __version__,
            "command": command,
            "settings": settings or {},
        }
        if loaded is not None:
            payload["inputs"] = [dataclasses.asdict(s) for s in loaded.sources]
            payload["skipped"] = list(loaded.skipped)
        payload["result"] = _jsonable(dataclasses.asdict(result))
        return json.dumps(payload, indent=2) + "\n"
    blocks: list[Block] = []
    if loaded is not None:
        blocks.append(Para(_input_line(loaded)))
    builders = {
        "summary": _summary_blocks,
        "flaky": _flaky_blocks,
        "compare": _compare_blocks,
        "power": _power_blocks,
    }
    blocks.extend(builders[command](result))
    if fmt == "markdown":
        return _markdown(blocks)
    return _text(blocks)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(_jsonable(v) for v in value)
    return value


def _input_line(loaded: Loaded) -> str:
    agents = len(by_agent(loaded.trials))
    tasks = len(by_task(loaded.trials))
    paths = [s.path for s in loaded.sources]
    where = paths[0] if len(paths) == 1 else f"{len(paths)} inputs"
    line = (
        f"Read {_count(len(loaded.trials), 'trial')} of {_count(agents, 'agent')} "
        f"on {_count(tasks, 'task')} from {where}."
    )
    if loaded.skipped:
        line += f" Skipped {_count(len(loaded.skipped), 'other result.json file')}."
    return line


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _num(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _reward(value: float) -> str:
    return f"{value:g}"


def _level(alpha: float) -> str:
    return f"{100 * (1 - alpha):g}%"


# summary ------------------------------------------------------------------------------


def _summary_blocks(summary: Summary) -> list[Block]:
    level = _level(summary.alpha)
    rows = []
    for a in summary.agents:
        ci = "-" if a.ci is None else f"[{a.ci[0]:.3f}, {a.ci[1]:.3f}]"
        rows.append(
            [
                a.agent,
                str(a.tasks),
                str(a.trials),
                str(a.invalid_trials),
                _num(a.mean),
                ci,
                _num(a.mean_invalid_as_zero),
            ]
        )
    blocks: list[Block] = [
        Table(
            ["agent", "tasks", "trials", "invalid", "mean", f"{level} CI", "invalid as 0"],
            rows,
            right={1, 2, 3, 4, 6},
        )
    ]
    with_k = [a for a in summary.agents if a.pass_at_k]
    if with_k:
        ks = sorted({k for a in with_k for k in a.pass_at_k})
        blocks.append(Heading("pass@k (unbiased estimator of Chen et al. 2021)"))
        blocks.append(
            Table(
                ["agent", *(f"pass@{k}" for k in ks)],
                [[a.agent, *(_num(a.pass_at_k.get(k)) for k in ks)] for a in with_k],
                right=set(range(1, len(ks) + 1)),
            )
        )
    notes = []
    for a in summary.agents:
        if a.invalid_trials and a.mean is not None:
            causes = ", ".join(f"{name} {n}" for name, n in a.invalid_causes.items())
            notes.append(
                f"{a.agent}: {_count(a.invalid_trials, 'invalid trial')} ({causes}) "
                f"{'is' if a.invalid_trials == 1 else 'are'} left out of the mean, as Harbor "
                f"does. Counted as 0 the mean would be {_num(a.mean_invalid_as_zero)} instead "
                f"of {_num(a.mean)}."
            )
        elif a.mean is None:
            notes.append(f"{a.agent}: no valid trial, so no mean.")
        if a.scored_tasks < a.tasks and a.mean is not None:
            missing = a.tasks - a.scored_tasks
            notes.append(
                f"{a.agent}: {_count(missing, 'task')} {'has' if missing == 1 else 'have'} "
                "no valid trial and drop out of the mean entirely."
            )
    notes.append(
        f"{level} CI: percentile bootstrap that resamples tasks and keeps each task's trials "
        f"together ({summary.resamples} resamples, seed {summary.seed})."
    )
    if with_k:
        notes.append(
            f"pass@k counts a trial as passed when its reward is at least "
            f"{_reward(summary.pass_threshold)}. The estimator needs k valid trials on every "
            "task, so k goes up to the fewest valid trials on any task."
        )
    blocks.append(Notes(notes))
    return blocks


# flaky --------------------------------------------------------------------------------


def _flaky_blocks(report: FlakyReport) -> list[Block]:
    blocks: list[Block] = []
    if report.findings:
        rows = []
        for f in report.findings:
            rewards = " ".join(_reward(r) for r in f.rewards) or "-"
            if f.invalid:
                rewards += f" (+{f.invalid} invalid)"
            rows.append([f.task, f.agent, f"{f.passed}/{f.trials}", rewards, KIND_TEXT[f.kind]])
        blocks.append(Table(["task", "agent", "passed", "rewards", "finding"], rows, right={2}))
    else:
        blocks.append(Para("No findings: every task's repeated trials agree."))
    rows = []
    for a in report.agents:
        disagree = str(a.flaky_tasks)
        if a.tasks_with_repeats:
            disagree += f" ({100 * a.flaky_tasks / a.tasks_with_repeats:.0f}%)"
        rows.append([a.agent, str(a.tasks), str(a.tasks_with_repeats), disagree])
    blocks.append(Table(["agent", "tasks", "with repeats", "disagree"], rows, right={1, 2, 3}))
    notes = [
        "A task disagrees when one agent's valid trials on it got different rewards. On such "
        "a task a single run is a coin flip; more trials per task average that noise down.",
        f"passed counts valid trials with a reward of at least {_reward(report.pass_threshold)}.",
    ]
    roles = {a.role for a in report.agents}
    if "oracle" in roles:
        notes.append(
            "oracle: any oracle trial below full reward means the task is broken (never "
            "passes) or flaky (passes only sometimes). Scores on such tasks measure the task, "
            "not the agent."
        )
    if "null" in roles:
        notes.append(
            "nop/null agent: any reward above 0 means the task gives credit without any work."
        )
    blocks.append(Notes(notes))
    return blocks


# compare ------------------------------------------------------------------------------


def _compare_blocks(c: Comparison) -> list[Block]:
    level = _level(c.alpha)
    patterns = "all sign patterns" if c.p_method == "exact" else f"{c.resamples} sign patterns"
    rows = [
        ["A", c.a, f"mean {c.mean_a:.3f}"],
        ["B", c.b, f"mean {c.mean_b:.3f}"],
        ["shared tasks", str(c.shared_tasks), "tasks where both agents have a valid trial"],
        ["difference", f"{c.difference:+.3f}", "A - B, mean over shared tasks"],
        [
            f"{level} CI",
            f"[{c.ci[0]:+.3f}, {c.ci[1]:+.3f}]",
            f"paired bootstrap over tasks, {c.resamples} resamples, seed {c.seed}",
        ],
        [
            "p-value",
            format_p(c.p_value).removeprefix("= "),
            f"two-sided paired sign-flip permutation test, {patterns}",
        ],
        ["tasks won", f"A {c.a_wins}, B {c.b_wins}", f"tied {c.ties}"],
    ]
    blocks: list[Block] = [
        Table(["", "", ""], rows),
        Para(c.message),
    ]
    notes = [
        "Each task counts once: an agent's task score is the mean of its valid trials there. "
        "evn summary weights each trial instead, as Harbor does, so its means can differ when "
        "tasks have different numbers of valid trials.",
    ]
    if c.only_a or c.only_b:
        left_out = len(c.only_a) + len(c.only_b)
        notes.append(
            f"{_count(left_out, 'task')} with a valid trial for only one agent "
            f"{'is' if left_out == 1 else 'are'} left out "
            f"({len(c.only_a)} only {c.a}, {len(c.only_b)} only {c.b})."
        )
    blocks.append(Notes(notes))
    return blocks


# power --------------------------------------------------------------------------------


def _power_blocks(p: PowerAnalysis) -> list[Block]:
    blocks: list[Block] = [
        Para(
            f"Detecting a gap between two agents on {_count(p.tasks, 'task')} x "
            f"{_count(p.trials, 'trial')} per task, two-sided alpha {p.alpha:g}, "
            f"power {p.power:g}."
        )
    ]
    if p.model == "binomial":
        assert p.rate is not None
        blocks.append(
            Para(
                f"Binomial model: pass rate {p.rate:g}, ICC {p.icc:g}, so between-task "
                f"variance {p.between:.4f} and within-task variance {p.within:.4f}."
            )
        )
    elif p.observed is not None:
        obs = p.observed
        icc = obs["icc"]
        blocks.append(
            Para(
                f"Variance from {p.agent}: {obs['tasks']} tasks, "
                f"{obs['trials_per_task']:.1f} valid trials per task, mean reward "
                f"{obs['mean']:.3f}. Between-task variance {p.between:.4f}, within-task "
                f"variance {p.within:.4f}" + (f" (ICC {icc:.2f})." if icc is not None else ".")
            )
        )
    blocks.append(Para(f"Minimum detectable difference: {p.detectable:.3f}"))
    blocks.append(
        Table(
            ["trials per task", f"detectable difference ({p.tasks} tasks)"],
            [[str(o.trials), f"{o.detectable:.3f}"] for o in p.by_trials],
            right={1},
        )
    )
    blocks.append(
        Table(
            ["gap", f"tasks needed ({_count(p.trials, 'trial')} per task)"],
            [[f"{o.gap:g}", str(o.tasks)] for o in p.tasks_for_gap],
            right={1},
        )
    )
    notes = [
        "Normal approximation to a two-sided paired test: detectable difference = "
        "(z[1 - alpha/2] + z[power]) x sqrt(Var(d) / tasks), where the per-task difference "
        "d has Var(d) = 2 (1 - correlation) between + 2 within / trials "
        f"= {p.variance:.4f} here.",
        *p.notes,
    ]
    blocks.append(Notes(notes))
    return blocks


# block rendering ----------------------------------------------------------------------


def _text(blocks: Sequence[Block]) -> str:
    out: list[str] = []
    previous: Block | None = None
    for block in blocks:
        if out and not isinstance(previous, Heading):
            out.append("")
        previous = block
        if isinstance(block, Table):
            out.extend(_text_table(block))
        elif isinstance(block, Heading):
            out.append(block.text)
        elif isinstance(block, Para):
            out.extend(_wrap(block.text) or [""])
        else:
            for item in block.items:
                out.extend(_wrap(item, initial_indent="- ", subsequent_indent="  "))
    return "\n".join(out) + "\n"


def _wrap(text: str, **indent: str) -> list[str]:
    return textwrap.wrap(text, WIDTH, break_on_hyphens=False, break_long_words=False, **indent)


def _text_table(table: Table) -> list[str]:
    widths = [
        max([len(h), *(len(row[i]) for row in table.rows)]) for i, h in enumerate(table.headers)
    ]

    def line(cells: Sequence[str]) -> str:
        parts = [
            cell.rjust(width) if i in table.right else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
        ]
        return "  ".join(parts).rstrip()

    lines = [line(row) for row in table.rows]
    if any(table.headers):
        lines.insert(0, line(table.headers))
    return lines


def _markdown(blocks: Sequence[Block]) -> str:
    out: list[str] = []
    for block in blocks:
        if out:
            out.append("")
        if isinstance(block, Table):
            out.extend(_markdown_table(block))
        elif isinstance(block, Heading):
            out.append(f"### {block.text}")
        elif isinstance(block, Para):
            out.append(block.text)
        else:
            out.extend(f"- {item}" for item in block.items)
    return "\n".join(out) + "\n"


def _markdown_table(table: Table) -> list[str]:
    def cell(text: str) -> str:
        return text.replace("|", "\\|")

    def row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cell(c) for c in cells) + " |"

    rule = ["---:" if i in table.right else "---" for i in range(len(table.headers))]
    return [row(table.headers), "| " + " | ".join(rule) + " |", *(row(r) for r in table.rows)]
