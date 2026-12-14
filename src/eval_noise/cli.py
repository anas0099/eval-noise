"""Command line interface: ``evn summary``, ``evn flaky``, ``evn compare``, ``evn power``.

Exit codes: 0 on success, 2 for usage and input errors.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from eval_noise import __version__
from eval_noise.analysis import (
    compare,
    find_flaky,
    power_from_data,
    power_from_rate,
    summarize,
)
from eval_noise.loaders import load_results
from eval_noise.model import InputError
from eval_noise.report import FORMATS, render

EXIT_OK = 0
EXIT_USAGE = 2


def _number(
    kind: Callable[[str], float], low: float, high: float, *, closed: bool = False
) -> Callable[[str], float]:
    """An argparse type that accepts numbers in (low, high), or [low, high] if closed."""

    def parse(text: str) -> float:
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
        inside = low <= value <= high if closed else low < value < high
        if not math.isfinite(value) or not inside:
            brackets = "[]" if closed else "()"
            raise argparse.ArgumentTypeError(
                f"must be in {brackets[0]}{low:g}, {high:g}{brackets[1]}, got {text}"
            )
        return value

    return parse


def _count(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


PROBABILITY = _number(float, 0.0, 1.0)
RESULTS_HELP = (
    "Harbor job directories or trial result.json files, or CSV, TSV, JSON or JSONL files "
    "with the columns task, agent, reward and optionally trial and valid"
)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", choices=FORMATS, default="text", help="output format")
    parser.add_argument("-o", "--output", type=Path, help="write the report to a file")
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for resampling (default 0, reproducible)"
    )
    parser.add_argument(
        "--resamples",
        type=_count(1),
        default=10_000,
        help="bootstrap resamples and sampled permutations (default 10000)",
    )


def _add_reading(parser: argparse.ArgumentParser, *, threshold: bool = False) -> None:
    parser.add_argument(
        "--reward-key",
        help="which Harbor reward to use when a trial has several (default: 'reward', or "
        "the only one)",
    )
    if threshold:
        parser.add_argument(
            "--pass-threshold",
            type=float,
            default=1.0,
            help="a trial passes when its reward is at least this (default 1)",
        )


def _add_alpha(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--alpha",
        type=PROBABILITY,
        default=0.05,
        help="significance level; confidence intervals are 1 - alpha (default 0.05)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evn",
        description="Error bars, paired comparisons, flaky-task detection and power analysis "
        "for agent benchmark results (Harbor job directories, CSV or JSONL).",
    )
    parser.add_argument("--version", action="version", version=f"eval-noise {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    summary = sub.add_parser(
        "summary", help="per-agent mean with a confidence interval, invalid trials and pass@k"
    )
    summary.add_argument("results", nargs="+", metavar="RESULTS", help=RESULTS_HELP)
    summary.set_defaults(subparser=summary)
    _add_alpha(summary)
    _add_reading(summary, threshold=True)
    _add_common(summary)

    flaky = sub.add_parser(
        "flaky", help="tasks whose repeated trials disagree; broken oracle and null-agent passes"
    )
    flaky.add_argument("results", nargs="+", metavar="RESULTS", help=RESULTS_HELP)
    flaky.set_defaults(subparser=flaky)
    _add_reading(flaky, threshold=True)
    _add_common(flaky)

    cmp = sub.add_parser("compare", help="is agent A really better than agent B?")
    cmp.add_argument("results", nargs="+", metavar="RESULTS", help=RESULTS_HELP)
    cmp.add_argument("--a", required=True, metavar="AGENT", help="first agent")
    cmp.add_argument("--b", required=True, metavar="AGENT", help="second agent")
    cmp.set_defaults(subparser=cmp)
    _add_alpha(cmp)
    _add_reading(cmp)
    _add_common(cmp)

    power = sub.add_parser(
        "power", help="smallest gap a benchmark of N tasks x K trials can detect"
    )
    power.add_argument(
        "--from",
        dest="source",
        nargs="+",
        metavar="RESULTS",
        help="estimate the variance from these results",
    )
    power.add_argument("--agent", help="agent whose results set the variance (with --from)")
    power.add_argument(
        "--tasks", type=_count(1), help="number of tasks N (with --from: as observed)"
    )
    power.add_argument(
        "--trials", type=_count(1), help="trials per task K (with --from: as observed)"
    )
    power.add_argument(
        "--rate", type=PROBABILITY, help="expected pass rate p for the binomial model"
    )
    power.add_argument(
        "--icc",
        type=_number(float, 0.0, 1.0, closed=True),
        default=0.0,
        help="binomial model: share of the variance between tasks (default 0)",
    )
    power.add_argument(
        "--correlation",
        type=_number(float, -1.0, 1.0, closed=True),
        default=0.0,
        help="correlation of the two agents' per-task scores (default 0)",
    )
    power.add_argument("--power", type=PROBABILITY, default=0.8, help="target power (default 0.8)")
    power.add_argument(
        "--gap",
        type=_number(float, 0.0, math.inf),
        action="append",
        help="report the tasks needed to detect this gap (repeatable)",
    )
    power.set_defaults(subparser=power)
    _add_alpha(power)
    _add_reading(power)
    _add_common(power)
    return parser


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    keys = (
        "seed",
        "resamples",
        "alpha",
        "pass_threshold",
        "reward_key",
        "power",
        "correlation",
    )
    return {key: getattr(args, key) for key in keys if hasattr(args, key)}


def _run(args: argparse.Namespace) -> str:
    settings = _settings(args)
    if args.command == "power":
        return _run_power(args, args.subparser, settings)
    loaded = load_results(args.results, args.reward_key)
    if args.command == "summary":
        result: Any = summarize(
            loaded.trials,
            alpha=args.alpha,
            resamples=args.resamples,
            seed=args.seed,
            pass_threshold=args.pass_threshold,
        )
    elif args.command == "flaky":
        result = find_flaky(loaded.trials, pass_threshold=args.pass_threshold)
    else:
        result = compare(
            loaded.trials,
            args.a,
            args.b,
            alpha=args.alpha,
            resamples=args.resamples,
            seed=args.seed,
        )
    return render(args.command, result, args.format, loaded=loaded, settings=settings)


def _run_power(
    args: argparse.Namespace, parser: argparse.ArgumentParser, settings: dict[str, Any]
) -> str:
    gaps = tuple(args.gap or ())
    if args.source:
        if args.rate is not None or args.icc != 0:
            parser.error("--rate and --icc belong to the binomial model; drop them with --from")
        loaded = load_results(args.source, args.reward_key)
        result = power_from_data(
            loaded.trials,
            args.agent,
            tasks=args.tasks,
            trials_per_task=args.trials,
            correlation=args.correlation,
            alpha=args.alpha,
            power=args.power,
            gaps=gaps,
        )
        return render("power", result, args.format, loaded=loaded, settings=settings)
    given = {"--tasks": args.tasks, "--trials": args.trials, "--rate": args.rate}
    missing = [flag for flag, value in given.items() if value is None]
    if missing:
        parser.error(
            "give --from RESULTS, or all of --tasks, --trials and --rate "
            f"(missing {', '.join(missing)})"
        )
    if args.agent:
        parser.error("--agent needs --from")
    result = power_from_rate(
        tasks=args.tasks,
        trials=args.trials,
        rate=args.rate,
        icc=args.icc,
        correlation=args.correlation,
        alpha=args.alpha,
        power=args.power,
        gaps=gaps,
    )
    return render("power", result, args.format, settings=settings)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = _run(args)
    except InputError as exc:
        print(f"evn: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.output is not None:
        try:
            args.output.write_text(report, encoding="utf-8")
        except OSError as exc:
            print(f"evn: error: cannot write {args.output}: {exc}", file=sys.stderr)
            return EXIT_USAGE
    else:
        sys.stdout.write(report)
    return EXIT_OK
