"""The `evn` command line: every command in every format, options and exit codes."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys

import pytest

from eval_noise import __version__

from helpers import ROOT

FORMATS = ("text", "json", "markdown")


def _results(fixtures):
    return {
        "summary": ["summary", fixtures / "harbor" / "two-agents"],
        "flaky": ["flaky", fixtures / "harbor" / "two-agents", fixtures / "harbor" / "oracle-nop"],
        "compare": [
            "compare",
            fixtures / "harbor" / "two-agents",
            "--a",
            "model-a",
            "--b",
            "model-b",
        ],
        "power-data": ["power", "--from", fixtures / "harbor" / "two-agents", "--agent", "model-a"],
        "power-rate": ["power", "--tasks", "50", "--trials", "3", "--rate", "0.4"],
    }


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("command", ["summary", "flaky", "compare", "power-data", "power-rate"])
def test_every_command_in_every_format(cli, fixtures, command, fmt):
    args = _results(fixtures)[command]
    code, out, err = cli(*args, "--format", fmt, "--resamples", "200")
    assert code == 0, err
    assert err == ""
    if fmt == "json":
        payload = json.loads(out)
        assert payload["tool"] == "eval-noise"
        assert payload["version"] == __version__
        assert payload["command"] == args[0]
        assert payload["settings"]["resamples"] == 200
        assert payload["result"]
    elif fmt == "markdown":
        assert "| --- |" in out or "| ---: |" in out
    else:
        assert "|" not in out


def test_summary_text(cli, fixtures):
    code, out, _ = cli("summary", fixtures / "harbor" / "two-agents", "--resamples", "200")
    assert code == 0
    assert out.startswith("Read 24 trials of 2 agents on 4 tasks from")
    assert re.search(r"terminus-2__model-a\s+4\s+12\s+1\s+0\.636\s+\[", out)
    assert "Counted as 0 the mean would be 0.583 instead of 0.636." in out
    assert "pass@2" in out


def test_summary_json(cli, fixtures):
    code, out, _ = cli(
        "summary", fixtures / "generic" / "results.csv", "--format", "json", "--resamples", "50"
    )
    assert code == 0
    payload = json.loads(out)
    assert payload["inputs"] == [
        {"path": str(fixtures / "generic" / "results.csv"), "kind": "csv", "trials": 12}
    ]
    alpha = payload["result"]["agents"][0]
    assert alpha["agent"] == "alpha"
    assert alpha["mean"] == pytest.approx(0.6)
    assert alpha["mean_invalid_as_zero"] == pytest.approx(0.5)
    # t1 passes 2 of 2, t2 0 of 2, t3 1 of 1 valid trial.
    assert alpha["pass_at_k"] == {"1": pytest.approx(2 / 3)}
    assert len(alpha["ci"]) == 2


def test_compare_text_and_json(cli, fixtures):
    args = ["compare", fixtures / "harbor" / "two-agents", "--a", "model-a", "--b", "model-b"]
    code, out, _ = cli(*args, "--resamples", "300")
    assert code == 0
    assert "The gap is within noise at this sample size" in out
    assert "tasks won     A 2, B 1" in out
    code, out, _ = cli(*args, "--resamples", "300", "--format", "json")
    result = json.loads(out)["result"]
    assert result["verdict"] == "noise"
    assert result["p_value"] == pytest.approx(0.75)
    assert result["a"] == "terminus-2__model-a"


def test_flaky_text_mentions_oracle_and_nop(cli, fixtures):
    code, out, _ = cli("flaky", fixtures / "harbor" / "oracle-nop")
    assert code == 0
    assert "oracle never passes: task broken" in out
    assert "oracle passes only sometimes: task flaky" in out
    assert "passes without any work" in out


def test_flaky_with_nothing_to_report(cli, tmp_path):
    path = tmp_path / "steady.csv"
    path.write_text("task,agent,reward\nt1,x,1\nt1,x,1\nt2,x,0\nt2,x,0\n")
    code, out, _ = cli("flaky", path)
    assert code == 0
    assert "No findings" in out


def test_power_text(cli):
    code, out, _ = cli("power", "--tasks", "100", "--trials", "1", "--rate", "0.5", "--gap", "0.1")
    assert code == 0
    assert "Minimum detectable difference: 0.198" in out
    assert re.search(r"^0\.1\s+393$", out, re.MULTILINE)
    assert "--icc 0" in out


def test_output_file(cli, fixtures, tmp_path):
    target = tmp_path / "report.md"
    code, out, _ = cli(
        "summary", fixtures / "generic" / "results.jsonl", "--format", "markdown", "-o", target
    )
    assert code == 0
    assert out == ""
    assert target.read_text().startswith("Read 12 trials of 2 agents on 3 tasks")


def test_seed_changes_intervals_and_is_reproducible(cli, fixtures):
    def ci(seed):
        _, out, _ = cli(
            "summary",
            ROOT / "examples" / "job",
            "--format",
            "json",
            "--resamples",
            "300",
            "--seed",
            seed,
        )
        return json.loads(out)["result"]["agents"][0]["ci"]

    assert ci("3") == ci("3")
    assert ci("3") != ci("4")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["summary", "does-not-exist"], "no such file"),
        (["compare", "{generic}", "--a", "alpha", "--b", "gamma"], "no agent 'gamma'"),
        (["compare", "{generic}", "--a", "alpha", "--b", "alpha"], "both name alpha"),
        (["power", "--from", "{harbor}"], "choose one with --agent"),
    ],
)
def test_input_errors_exit_2(cli, fixtures, args, message):
    paths = {
        "{generic}": str(fixtures / "generic" / "results.csv"),
        "{harbor}": str(fixtures / "harbor" / "two-agents"),
    }
    code, out, err = cli(*(paths.get(a, a) for a in args))
    assert code == 2
    assert out == ""
    assert err.startswith("evn: error: ")
    assert message in err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "required"),
        (["summary"], "required"),
        (["compare", "x.csv", "--a", "alpha"], "--b"),
        (["summary", "x.csv", "--alpha", "1.5"], "must be in (0, 1)"),
        (["summary", "x.csv", "--resamples", "0"], "at least 1"),
        (["summary", "x.csv", "--format", "html"], "invalid choice"),
        (["power", "--tasks", "10"], "missing --trials, --rate"),
        (["power", "--tasks", "10", "--trials", "2", "--rate", "0.5", "--agent", "x"], "--from"),
        (["power", "--from", "x.csv", "--rate", "0.5"], "binomial model"),
        (["power", "--tasks", "10", "--trials", "2", "--rate", "1"], "must be in (0, 1)"),
        (["power", "--tasks", "10", "--trials", "2", "--rate", "0.5", "--gap", "0"], "--gap"),
    ],
)
def test_usage_errors_exit_2(cli, args, message):
    code, _, err = cli(*args)
    assert code == 2
    assert message in err


def test_unwritable_output_exits_2(cli, fixtures, tmp_path):
    code, _, err = cli(
        "summary", fixtures / "generic" / "results.csv", "-o", tmp_path / "missing" / "out.txt"
    )
    assert code == 2
    assert "cannot write" in err


def test_version(cli):
    code, out, _ = cli("--version")
    assert code == 0
    assert out.strip() == f"eval-noise {__version__}"


def test_module_entry_point(fixtures):
    result = subprocess.run(
        [sys.executable, "-m", "eval_noise", "flaky", str(fixtures / "generic" / "results.csv")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "repeated trials disagree" in result.stdout


def _readme_examples():
    """Every ```text block in the README that starts with `$ evn ...`."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for block in re.findall(r"```text\n(.*?)```", readme, re.DOTALL):
        first, _, rest = block.partition("\n")
        if first.startswith("$ evn "):
            yield pytest.param(first[2:], rest, id=first[6:40])


@pytest.mark.parametrize(("command", "expected"), list(_readme_examples()))
def test_readme_examples_are_real_output(cli, command, expected, monkeypatch):
    monkeypatch.chdir(ROOT)
    code, out, err = cli(*shlex.split(command)[1:])
    assert code == 0, err
    assert out == expected


def test_readme_has_examples():
    assert len(list(_readme_examples())) >= 4


@pytest.mark.skipif(os.name == "nt", reason="the example generator writes POSIX paths")
def test_example_generator_is_deterministic(tmp_path):
    script = ROOT / "examples" / "make_example_job.py"
    copy = tmp_path / "make_example_job.py"
    copy.write_text(script.read_text())
    subprocess.run([sys.executable, str(copy)], check=True, capture_output=True)
    generated = sorted(p.relative_to(tmp_path / "job") for p in (tmp_path / "job").rglob("*.json"))
    shipped = sorted(
        p.relative_to(ROOT / "examples" / "job")
        for p in (ROOT / "examples" / "job").rglob("*.json")
    )
    assert generated == shipped
    for rel in generated:
        assert (tmp_path / "job" / rel).read_bytes() == (
            ROOT / "examples" / "job" / rel
        ).read_bytes()
