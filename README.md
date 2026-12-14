# eval-noise

[![CI](https://github.com/anas0099/eval-noise/actions/workflows/ci.yml/badge.svg)](https://github.com/anas0099/eval-noise/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/anas0099/eval-noise/blob/main/LICENSE)

**Is agent A really better than agent B, or is the gap noise? Error bars, paired tests,
flaky-task detection and power analysis for agent benchmark results.**

`evn` reads Harbor job directories, or a CSV or JSON Lines file of rewards, and answers four
questions: how precise is each agent's score (`evn summary`), which tasks give different answers
on repeated runs (`evn flaky`), whether a gap between two agents is real (`evn compare`), and how
large a gap a benchmark of a given size can detect at all (`evn power`).

## Why this exists

A benchmark score is a sample. The tasks are a sample of the tasks you could have written, and
each run of a nondeterministic agent is a sample of what it might have done. Two scores a few
points apart can come from the same agent. Leaderboards and pull requests rarely show how wide
that spread is.

- **Scores need error bars.** Evan Miller's "Adding Error Bars to Evals" (arXiv:2411.00640, 2024)
  makes the case for reporting evaluation results with standard errors, for clustered errors
  when questions are not independent, for comparing two models through paired differences on the
  same questions, and for a power analysis to choose how many questions an eval needs. `evn`
  applies these ideas to agent benchmarks, with resampling in place of the paper's formulas: the
  task is the cluster, and its repeated trials stay together.
- **Excluded trials move the mean.** Harbor leaves trials with an invalid reward (an API outage,
  a sandbox that never started) out of both the numerator and the denominator of the mean; its
  error-classification doc gives the example that rewards 0, 1 and an invalid 1 average to 0.5.
  That is the right rule for infrastructure failures. But if failures cluster on long, hard tasks,
  the trials that disappear are mostly ones the agent would have failed, and the score goes up.
  `evn summary` shows the mean both ways.
- **Tasks can be flaky too.** An oracle that passes only sometimes makes every agent's score on
  that task partly luck. Terminal-Bench issue
  [#2973, "wal-recovery-ordering: flaky oracle"](https://github.com/harbor-framework/terminal-bench/issues/2973),
  is one such report. `evn flaky` lists tasks whose repeated trials disagree, and treats the
  `oracle` and `nop` agents as checks on the tasks themselves.
- **pass@k from repeated trials should use all of them.** `evn` uses the unbiased estimator of
  Chen et al., "Evaluating Large Language Models Trained on Code" (arXiv:2107.03374, 2021).

## Features

- **Harbor-native.** Point it at a job directory. It finds every trial's `result.json`, skips
  the job-level one, reads the agent, model, task, reward and exception, and honors Harbor's
  `reward_valid`.
- **Task-clustered confidence intervals** for each agent's mean, next to the mean you would get
  if invalid trials counted as failures.
- **Unbiased pass@k** for every k up to the number of trials per task.
- **Paired comparison** over shared tasks: mean difference, paired bootstrap CI, a two-sided
  sign-flip permutation test, wins, losses and ties, and a plain-language verdict.
- **Flaky-task report**, with special rules for `oracle` (anything below full reward means a
  broken or flaky task) and `nop` (any reward means the task passes without work).
- **Power analysis** from your own results or from a binomial model: the smallest gap N tasks
  x K trials can detect, and the number of tasks needed for a given gap.
- **Text, JSON and Markdown output.** Markdown tables paste straight into a pull request.
- **Reproducible.** Every random step is seeded (`--seed`, default 0).
- **No runtime dependencies** beyond the Python standard library.

## Quickstart

```bash
pip install git+https://github.com/anas0099/eval-noise

evn summary jobs/2026-12-01__09-00-00          # one Harbor job
evn summary jobs/                              # every job under a folder
evn flaky jobs/                                # tasks whose repeated trials disagree
evn compare jobs/ --a model-a --b model-b      # is the gap real?
evn power --from jobs/ --agent model-a         # what gap can this benchmark detect?
evn power --tasks 100 --trials 3 --rate 0.5    # same, before running anything
evn summary results.csv --format markdown -o summary.md
```

Every command takes `--format text|json|markdown`, `--seed` (default 0), `--resamples` (default
10000) and `-o FILE`. Exit codes: `0` on success, `2` for usage and input errors.

### Inputs

`RESULTS` can be any mix of these; the format is detected from the path.

**Harbor job directories.** `evn` walks the directory, reads every trial `result.json` (Harbor's
`TrialResult`) and skips the job-level `result.json`. Once a directory holds a trial result, its
subdirectories are not searched, so a `result.json` that an agent wrote into its logs or
artifacts is never counted. A single trial's `result.json` works too.

- **Agent.** `agent_info.name`, plus `__` and `model_info.name` when there is a model, like the
  keys in Harbor's job stats: `terminus-2__model-a`. `--a`, `--b` and `--agent` accept the full
  label, or just the agent or the model name when only one label matches.
- **Reward.** `verifier_result.rewards["reward"]`, or the only reward when there is one. Pick
  another key with `--reward-key`.
- **Validity.** Harbor's `reward_valid`. For result files written before Harbor stored it,
  `evn` applies Harbor's error policy table to the recorded exceptions.

**CSV, TSV, JSON Lines or a JSON list** with one row per trial:

| column | required | meaning |
| --- | --- | --- |
| `task` | yes | task name |
| `agent` | yes | agent (or agent and model) name |
| `reward` | yes | a number; empty or `null` means the trial has no reward and is invalid |
| `trial` | no | trial id, used to catch the same trial passed twice |
| `valid` | no | `false`, `0` or `no` leaves the trial out of the mean; empty means valid |

```csv
task,agent,reward,trial,valid
fix-permissions,model-a,1,1,
fix-permissions,model-a,0,2,
fix-permissions,model-b,1,1,false
```

## Example

The outputs below are real. `examples/job/` is a synthetic Harbor job written by
[`examples/make_example_job.py`](https://github.com/anas0099/eval-noise/blob/main/examples/make_example_job.py):
one agent harness with two models, 30 tasks, 3 trials each. `model-a` is built to be stronger.
Its chance of passing is higher on every task, and averaged over these 30 tasks its true pass
rate is 0.070 above `model-b`'s. On hard tasks `model-b` sometimes hits an API rate limit and
fails, which Harbor marks as invalid. The files follow Harbor's `TrialResult` schema; Harbor's
own models load them unchanged.

**Summary.** `model-b` lost 7 trials to rate limits. Harbor leaves them out, which lifts its mean
from 0.478 to 0.518. Each interval is about 0.29 wide, and the two overlap almost entirely.
`model-b` gets no pass@2 or pass@3 because two of its tasks kept only one valid trial.

```text
$ evn summary examples/job
Read 180 trials of 2 agents on 30 tasks from examples/job.

agent                tasks  trials  invalid   mean  95% CI          invalid as 0
terminus-2__model-a     30      90        0  0.544  [0.400, 0.689]         0.544
terminus-2__model-b     30      90        7  0.518  [0.375, 0.659]         0.478

pass@k (unbiased estimator of Chen et al. 2021)
agent                pass@1  pass@2  pass@3
terminus-2__model-a   0.544   0.667   0.767
terminus-2__model-b   0.483       -       -

- terminus-2__model-b: 7 invalid trials (ApiRateLimitError 7) are left out of the mean, as Harbor
  does. Counted as 0 the mean would be 0.478 instead of 0.518.
- 95% CI: percentile bootstrap that resamples tasks and keeps each task's trials together (10000
  resamples, seed 0).
- pass@k counts a trial as passed when its reward is at least 1. The estimator needs k valid trials
  on every task, so k goes up to the fewest valid trials on any task.
```

**Compare.** `model-a` really is better here, by construction, and the observed gap (+0.061) is
close to the true one. Thirty tasks with three trials each still cannot tell it from noise:

```text
$ evn compare examples/job --a model-a --b model-b
Read 180 trials of 2 agents on 30 tasks from examples/job.

A             terminus-2__model-a  mean 0.544
B             terminus-2__model-b  mean 0.483
shared tasks  30                   tasks where both agents have a valid trial
difference    +0.061               A - B, mean over shared tasks
95% CI        [-0.067, +0.200]     paired bootstrap over tasks, 10000 resamples, seed 0
p-value       0.418                two-sided paired sign-flip permutation test, 10000 sign patterns
tasks won     A 9, B 5             tied 16

The gap is within noise at this sample size: the 95% CI [-0.067, +0.200] includes 0 and p = 0.418.
With 30 shared tasks, only a true gap of about 0.191 or more would be detected reliably (80% power).
Confirming a gap of 0.061 would take about 292 tasks with the same number of trials per task.

- Each task counts once: an agent's task score is the mean of its valid trials there. evn summary
  weights each trial instead, as Harbor does, so its means can differ when tasks have different
  numbers of valid trials.
```

"Within noise" does not mean "equal". It means this benchmark is too small to say.

**Power.** Planning from `model-a`'s results: half of the variance sits between tasks (ICC 0.52),
so going from 3 to 10 trials per task barely helps, while more tasks do.

```text
$ evn power --from examples/job --agent model-a
Read 180 trials of 2 agents on 30 tasks from examples/job.

Detecting a gap between two agents on 30 tasks x 3 trials per task, two-sided alpha 0.05, power 0.8.

Variance from terminus-2__model-a: 30 tasks, 3.0 valid trials per task, mean reward 0.544.
Between-task variance 0.1315, within-task variance 0.1222 (ICC 0.52).

Minimum detectable difference: 0.300

trials per task  detectable difference (30 tasks)
1                                           0.364
2                                           0.318
3                                           0.300
5                                           0.286
10                                          0.274

gap   tasks needed (3 trials per task)
0.02                              6762
0.05                              1082
0.1                                271

- Normal approximation to a two-sided paired test: detectable difference = (z[1 - alpha/2] +
  z[power]) x sqrt(Var(d) / tasks), where the per-task difference d has Var(d) = 2 (1 - correlation)
  between + 2 within / trials = 0.3446 here.
- Assumes the two agents' per-task scores are uncorrelated (--correlation 0). Agents usually find
  the same tasks hard, so the real detectable gap of a paired comparison is often smaller.
```

The detectable gap here (0.300) is larger than the one `evn compare` reported (0.191) because
`compare` measures the spread of the actual paired differences, which already reflects how much
the two agents agree on which tasks are hard. `power` has only one agent to go on, so it assumes
no agreement unless you pass `--correlation`.

Before any run, the binomial model answers the same question from a guessed pass rate. `--icc`
sets the share of variance between tasks; the default 0 treats every trial as an independent coin
flip, which makes extra trials look as good as extra tasks.

```text
$ evn power --tasks 100 --trials 3 --rate 0.5 --icc 0.5
Detecting a gap between two agents on 100 tasks x 3 trials per task, two-sided alpha 0.05, power
0.8.

Binomial model: pass rate 0.5, ICC 0.5, so between-task variance 0.1250 and within-task variance
0.1250.

Minimum detectable difference: 0.162

trials per task  detectable difference (100 tasks)
1                                            0.198
2                                            0.172
3                                            0.162
5                                            0.153
10                                           0.147

gap   tasks needed (3 trials per task)
0.02                              6541
0.05                              1047
0.1                                262

- Normal approximation to a two-sided paired test: detectable difference = (z[1 - alpha/2] +
  z[power]) x sqrt(Var(d) / tasks), where the per-task difference d has Var(d) = 2 (1 - correlation)
  between + 2 within / trials = 0.3333 here.
- Assumes the two agents' per-task scores are uncorrelated (--correlation 0). Agents usually find
  the same tasks hard, so the real detectable gap of a paired comparison is often smaller.
```

**Flaky tasks.** On the example job, 11 of `model-a`'s 30 tasks and 12 of `model-b`'s 28 tasks
with repeats got different rewards on different trials. The bundled test fixture
`tests/fixtures/harbor/oracle-nop` holds an `oracle` and a `nop` run, where the rules are
stricter:

```text
$ evn flaky tests/fixtures/harbor/oracle-nop
Read 19 trials of 2 agents on 5 tasks from tests/fixtures/harbor/oracle-nop.

task            agent   passed  rewards         finding
build-cache     oracle     0/3  0 0 0           oracle never passes: task broken
dns-zone-check  oracle     0/0  - (+2 invalid)  oracle has no valid trial
merge-csv       nop        1/1  1               passes without any work
parse-logs      oracle     2/3  1 1 0           oracle passes only sometimes: task flaky

agent   tasks  with repeats  disagree
nop         5             0         0
oracle      5             4   1 (25%)

- A task disagrees when one agent's valid trials on it got different rewards. On such a task a
  single run is a coin flip; more trials per task average that noise down.
- passed counts valid trials with a reward of at least 1.
- oracle: any oracle trial below full reward means the task is broken (never passes) or flaky
  (passes only sometimes). Scores on such tasks measure the task, not the agent.
- nop/null agent: any reward above 0 means the task gives credit without any work.
```

## How it works

**The task is the unit.** Trials of the same task are not independent: a hard task fails for
every run of a weak agent. Treating 90 trials as 90 independent draws would make intervals far
too narrow, so every resampling step draws whole tasks and keeps their trials together.

**`evn summary`.** The mean is Harbor's: the sum of valid rewards over the number of valid
trials. The interval is a percentile bootstrap: draw tasks with replacement, recompute the mean
over all their valid trials, repeat `--resamples` times, and take the 2.5% and 97.5% points
(`--alpha` changes the level). "invalid as 0" divides the same sum by all trials. pass@k for a
task with n valid trials, c of them passing (reward at least `--pass-threshold`, default 1), is
`1 - C(n - c, k) / C(n, k)`, averaged over tasks. It needs n >= k on every task, so k stops at
the fewest valid trials on any task, and pass@k is only reported when some task has repeats.

**`evn compare`.** Each agent's task score is the mean of its valid trials on that task, and only
tasks where both agents have a valid trial count. With per-task differences `d = A - B`:

- the gap is the mean of `d`, so each task counts once;
- the confidence interval is a percentile bootstrap of that mean over tasks;
- the p-value comes from a sign-flip permutation test. If the agents were interchangeable, each
  `d` would be as likely to have the opposite sign, so the p-value is the share of sign patterns
  whose mean is at least as far from 0 as the observed one. With 12 or fewer non-zero differences
  all patterns are enumerated; otherwise `--resamples` random patterns are drawn and the observed
  one is counted too, so p is never 0;
- the verdict says one agent is better only when the interval excludes 0 and p is below
  `--alpha`. When both agree there is no evidence, the gap is within noise. When they disagree,
  the verdict is "borderline".

The verdict also reports the gap the comparison could detect at 80% power,
`(z[1 - alpha/2] + z[0.8]) x sd(d) / sqrt(tasks)` (2.80 x sd(d) / sqrt(tasks) at alpha 0.05), and
how many tasks the observed gap would need.

**`evn flaky`.** For each agent and task, the valid rewards are compared. A regular agent is
reported when they differ. An agent named `oracle` is reported for any valid trial below
`--pass-threshold` (never passing: broken; sometimes: flaky) and when no trial was valid. An
agent named `nop`, `noop` or `null` is reported for any reward above 0.

**`evn power`.** Two agents are compared on N tasks with K trials each. Each agent's task score
has variance `between + within / K`, where `between` is the variance of true task scores and
`within` the variance of single trials around them. The two agents share the task's difficulty,
so their true task scores correlate (`--correlation`, default 0); trial noise does not. The
per-task difference then has variance

```text
Var(d) = 2 (1 - correlation) between + 2 within / K
```

and a two-sided paired z-test detects a true gap of at least

```text
(z[1 - alpha/2] + z[power]) x sqrt(Var(d) / N)
```

The inverse gives the tasks needed for a gap D: `N = ceil((z[1 - alpha/2] + z[power])^2 Var(d) / D^2)`.
With `--from`, `between` and `within` come from one agent's results through a one-way
random-effects ANOVA (method of moments, clipped at 0), and N and K default to what was observed.
With `--rate p`, a trial's variance is `p (1 - p)`, split into `between = icc p (1 - p)` and
`within = (1 - icc) p (1 - p)`.

This is a normal approximation. It is optimistic for small N, and for pass rates close to 0 or 1
where rewards are far from normal; treat its numbers as a guide to the order of magnitude.

## Limitations

- **Tasks are treated as a sample.** The intervals answer "how would this score move on another
  set of tasks like these?". If the only question is how an agent does on exactly these tasks,
  only trial noise matters and the intervals are wider than they need to be.
- **Percentile bootstrap intervals are approximate,** and too narrow with few tasks. Below about
  20 tasks, read them as rough.
- **Invalid trials are unknowable.** `evn` cannot tell what an invalid trial would have scored.
  "invalid as 0" is the pessimistic reading, not a correction.
- **Different weights on purpose.** `summary` weights each valid trial, as Harbor does; `compare`
  and pass@k weight each task equally. They agree when every task has the same number of valid
  trials.
- **The permutation test assumes the two agents are exchangeable within a task,** and the
  verdict covers one comparison. Comparing many pairs makes some look significant by chance.
- **Power analysis assumes both agents have the same variance components** as the agent the
  numbers come from, and the binomial model ignores reward values other than 0 and 1.
- **Harbor details.** Multi-step trials are read through the trial-level `verifier_result`. Tasks
  are identified by `task_name` and agents by agent and model name, not by dataset, so two datasets
  with a task of the same name are merged.

## Development

```bash
git clone https://github.com/anas0099/eval-noise
cd eval-noise
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest
```

The test suite runs offline in about a second. It also runs every `$ evn` example in this README
and fails if the output has changed, and it regenerates `examples/job/` with
`examples/make_example_job.py` and checks that the files are identical.

## References

- Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model
  Evaluations", [arXiv:2411.00640](https://arxiv.org/abs/2411.00640) (2024).
- Mark Chen et al., "Evaluating Large Language Models Trained on Code",
  [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) (2021). The unbiased pass@k estimator.
- Harbor, [error classification](https://github.com/harbor-framework/harbor/blob/main/docs-mintlify/jobs/error-classification.mdx):
  invalid rewards count in neither the numerator nor the denominator of the mean.
- Terminal-Bench issue [#2973, "wal-recovery-ordering: flaky oracle"](https://github.com/harbor-framework/terminal-bench/issues/2973).

## License

[MIT](https://github.com/anas0099/eval-noise/blob/main/LICENSE) © 2026 Anas Ansari
