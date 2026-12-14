# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [0.1.0] - 2026-12-14

Initial release.

### Added

- `evn summary`: per-agent tasks, trials and invalid trials, the mean reward with a
  task-clustered bootstrap confidence interval, the mean with invalid trials counted as 0, and
  unbiased pass@k (Chen et al. 2021) up to the fewest valid trials on any task.
- `evn flaky`: tasks whose repeated trials disagree, with per-task pass counts. Any oracle trial
  below full reward marks a broken or flaky task; any reward for a `nop` or `null` agent marks a
  task that passes without work.
- `evn compare`: paired comparison of two agents over their shared tasks, with the mean
  difference, a paired bootstrap confidence interval, a two-sided sign-flip permutation p-value,
  wins, losses and ties, and a plain-language verdict.
- `evn power`: the smallest gap N tasks x K trials can detect, and the tasks needed for a given
  gap, from observed between-task and within-task variance (`--from`) or a binomial model
  (`--rate`, `--icc`).
- Input from Harbor job directories and trial `result.json` files (honoring `reward_valid`), and
  from CSV, TSV, JSON and JSON Lines files.
- Text, JSON and Markdown output, `--seed`, `--resamples` and `-o`.
- A synthetic Harbor job in `examples/job/` and the script that generates it.

[0.1.0]: https://github.com/anas0099/eval-noise/releases/tag/v0.1.0
