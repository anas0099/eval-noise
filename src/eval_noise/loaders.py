"""Read trial results: Harbor job directories, CSV, and JSON Lines.

Harbor writes one ``result.json`` per trial, in ``<job dir>/<trial name>/``, plus a
job-level ``result.json`` with aggregate stats. Generic files have one row per
trial with the columns ``task``, ``agent``, ``reward`` and optionally ``trial`` and
``valid``.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval_noise.model import LABEL_SEPARATOR, InputError, Trial

# Harbor exception types whose reward does not count, from Harbor's error policy
# table (src/harbor/models/trial/error_policy.py, has_valid_reward=False). Only
# used for result files written before Harbor serialized ``reward_valid`` and
# ``exception_info.policy``; newer files carry the verdict themselves.
INVALID_REWARD_EXCEPTIONS = frozenset(
    {
        "EnvironmentStartTimeoutError",
        "SandboxBuildFailedError",
        "AgentSetupTimeoutError",
        "HealthcheckError",
        "SandboxLikelyOutOfMemoryError",
        "MemoryLimitExceededError",
        "SSHAccessError",
        "GKEExecStreamClosedError",
        "GKEPodNotFoundError",
        "RuntimeRequestError",
        "AddTestsDirError",
        "DownloadVerifierDirError",
        "ApiError",
        "ApiRateLimitError",
        "ApiInternalServerError",
        "ApiOverloadedError",
        "ApiConnectionClosedError",
        "ApiResponseStalledError",
        "UnknownApiError",
        "NetworkConnectionError",
        "ApiConnectionError",
        "ApiUsageLimitError",
        "RateLimitError",
        "InternalServerError",
        "ServiceUnavailableError",
        "APIConnectionError",
        "APIError",
        "Timeout",
        "UnsupportedModelParametersError",
        "BadRequestError",
        "UnprocessableEntityError",
        "UnsupportedParamsError",
        "APIResponseValidationError",
        "BudgetExceededError",
        "VerifierTimeoutError",
        "RewardFileNotFoundError",
        "RewardFileEmptyError",
        "VerifierOutputParseError",
        "AgentAuthenticationError",
        "ModelNotFoundError",
        "ApiProviderResourceNotFoundError",
        "AgentVersionTooOldError",
        "AuthenticationError",
        "PermissionDeniedError",
        "NotFoundError",
        "ServiceOperationsUnsupportedError",
        "VercelScopeError",
        "DspyImportError",
        "MissingExtraError",
        "RegradeError",
        "CancelledError",
    }
)

DEFAULT_REWARD_KEY = "reward"
RESULT_FILE = "result.json"
TRUE_WORDS = frozenset({"1", "true", "t", "yes", "y"})
FALSE_WORDS = frozenset({"0", "false", "f", "no", "n"})


@dataclass
class Source:
    """One input path and what was read from it."""

    path: str
    kind: str
    trials: int = 0


@dataclass
class Loaded:
    """Everything read from the input paths."""

    trials: list[Trial]
    sources: list[Source]
    skipped: list[str] = field(default_factory=list)


def load_results(paths: Sequence[str | Path], reward_key: str | None = None) -> Loaded:
    """Read every path, detect its format, and return the trials sorted and checked."""
    if not paths:
        raise InputError("no results given")
    trials: list[Trial] = []
    sources: list[Source] = []
    skipped: list[str] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise InputError(f"{path}: no such file or directory")
        if path.is_dir():
            found = list(_read_harbor_dir(path, reward_key, skipped))
            if not found:
                raise InputError(f"{path}: no Harbor trial result.json files found")
            source = Source(str(path), "harbor")
        else:
            kind, found = _read_file(path, reward_key)
            source = Source(str(path), kind)
        source.trials = len(found)
        trials.extend(found)
        sources.append(source)
    _check_duplicates(trials)
    trials.sort(key=lambda t: (t.agent, t.task, t.trial))
    return Loaded(trials, sources, skipped)


def _check_duplicates(trials: list[Trial]) -> None:
    seen: dict[tuple[str, str, str], str] = {}
    for trial in trials:
        key = (trial.agent, trial.task, trial.trial)
        if key in seen:
            raise InputError(
                f"trial {trial.trial!r} of {trial.agent} on {trial.task} appears twice "
                f"({seen[key]} and {trial.source}); pass each result only once"
            )
        seen[key] = trial.source


# Harbor -------------------------------------------------------------------------------


def _read_harbor_dir(root: Path, reward_key: str | None, skipped: list[str]) -> Iterator[Trial]:
    """Walk a job directory (or a folder of jobs) for trial result files.

    The job-level result.json is skipped. Once a directory holds a trial result, its
    subdirectories (agent logs, artifacts) are not searched: a file there was written
    by the agent or the task, not by Harbor.
    """
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if RESULT_FILE not in filenames:
            continue
        path = Path(dirpath) / RESULT_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            skipped.append(f"{path} (not valid JSON)")
            continue
        if _is_trial_result(data):
            dirnames[:] = []
            yield harbor_trial(data, str(path), reward_key)
        elif not _is_job_result(data):
            skipped.append(f"{path} (not a Harbor trial result)")


def _is_trial_result(data: Any) -> bool:
    return isinstance(data, dict) and "task_name" in data and "agent_info" in data


def _is_job_result(data: Any) -> bool:
    return isinstance(data, dict) and "n_total_trials" in data and "stats" in data


def harbor_trial(data: dict[str, Any], where: str, reward_key: str | None = None) -> Trial:
    """Turn one serialized Harbor ``TrialResult`` into a :class:`Trial`."""
    task = data.get("task_name")
    if not isinstance(task, str) or not task:
        raise InputError(f"{where}: trial result has no task_name")
    agent_info = _object(data.get("agent_info"))
    name = agent_info.get("name") or "unknown"
    model = _object(agent_info.get("model_info")).get("name")
    agent = f"{name}{LABEL_SEPARATOR}{model}" if model else str(name)
    trial_id = data.get("trial_name") or data.get("id") or Path(where).parent.name

    exceptions = _recorded_exceptions(data)
    rewards = _object(data.get("verifier_result")).get("rewards")
    reward = _pick_reward(rewards, reward_key, where) if rewards else None

    stored = data.get("reward_valid")
    if isinstance(stored, bool):
        valid = stored
    else:
        valid = bool(rewards) and all(_exception_keeps_reward(e) for e in exceptions)
    error = exceptions[0].get("exception_type") if exceptions else None
    return Trial(
        agent=agent,
        task=task,
        trial=str(trial_id),
        reward=reward,
        valid=valid and reward is not None,
        source=where,
        error=str(error) if error else None,
    )


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _recorded_exceptions(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Trial-level exception first, then step exceptions, like Harbor's own method."""
    found: list[dict[str, Any]] = []
    if isinstance(data.get("exception_info"), dict):
        found.append(data["exception_info"])
    steps = data.get("step_results")
    for step in steps if isinstance(steps, list) else []:
        if isinstance(step, dict) and isinstance(step.get("exception_info"), dict):
            found.append(step["exception_info"])
    return found


def _exception_keeps_reward(info: dict[str, Any]) -> bool:
    for container in (info.get("policy"), info.get("policy_override")):
        if isinstance(container, dict) and isinstance(container.get("has_valid_reward"), bool):
            return container["has_valid_reward"]
    return info.get("exception_type") not in INVALID_REWARD_EXCEPTIONS


def _pick_reward(rewards: Any, reward_key: str | None, where: str) -> float:
    if not isinstance(rewards, dict):
        raise InputError(f"{where}: verifier_result.rewards is not an object")
    if reward_key is not None:
        if reward_key not in rewards:
            keys = ", ".join(sorted(rewards))
            raise InputError(f"{where}: no reward named {reward_key!r} (rewards: {keys})")
        value = rewards[reward_key]
    elif DEFAULT_REWARD_KEY in rewards:
        value = rewards[DEFAULT_REWARD_KEY]
    elif len(rewards) == 1:
        value = next(iter(rewards.values()))
    else:
        keys = ", ".join(sorted(rewards))
        raise InputError(f"{where}: several rewards ({keys}); choose one with --reward-key")
    return _number(value, where)


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            raise InputError(f"{where}: reward {value!r} is not a number") from None
    else:
        raise InputError(f"{where}: reward {value!r} is not a number")
    if not math.isfinite(number):
        raise InputError(f"{where}: reward {value!r} is not a finite number")
    return number


# Files --------------------------------------------------------------------------------


def _read_file(path: Path, reward_key: str | None) -> tuple[str, list[Trial]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"{path}: cannot read file ({exc})") from None
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _read_json(path, text, reward_key)
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl", _read_jsonl(path, text)
    if suffix == ".tsv":
        return "tsv", _read_csv(path, text, "\t")
    if suffix == ".csv":
        return "csv", _read_csv(path, text, ",")
    if text.lstrip().startswith("{"):
        return "jsonl", _read_jsonl(path, text)
    return "csv", _read_csv(path, text, ",")


def _read_json(path: Path, text: str, reward_key: str | None) -> tuple[str, list[Trial]]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputError(f"{path}: not valid JSON ({exc.msg}, line {exc.lineno})") from None
    if _is_trial_result(data):
        return "harbor", [harbor_trial(data, str(path), reward_key)]
    if _is_job_result(data):
        embedded = [t for t in data.get("trial_results") or [] if _is_trial_result(t)]
        if not embedded:
            raise InputError(
                f"{path}: this Harbor job result lists no trials; pass the job directory"
            )
        return "harbor", [
            harbor_trial(t, f"{path}#trial_results[{i}]", reward_key)
            for i, t in enumerate(embedded)
        ]
    if isinstance(data, list):
        rows = []
        for i, row in enumerate(data, start=1):
            if not isinstance(row, dict):
                raise InputError(f"{path}: item {i} is not an object")
            rows.append((f"{path}:item {i}", row))
        return "json", _rows_to_trials(path, rows)
    raise InputError(f"{path}: not a Harbor result.json or a list of trial records")


def _read_jsonl(path: Path, text: str) -> list[Trial]:
    rows: list[tuple[str, dict[str, Any]]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputError(f"{where}: not valid JSON ({exc.msg})") from None
        if not isinstance(row, dict):
            raise InputError(f"{where}: expected a JSON object per line")
        rows.append((where, row))
    return _rows_to_trials(path, rows)


def _read_csv(path: Path, text: str, delimiter: str) -> list[Trial]:
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    if not reader.fieldnames:
        raise InputError(f"{path}: empty file")
    reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
    rows = [(f"{path}:{reader.line_num}", row) for row in reader]
    return _rows_to_trials(path, rows)


def _rows_to_trials(path: Path, rows: list[tuple[str, dict[str, Any]]]) -> list[Trial]:
    if not rows:
        raise InputError(f"{path}: no rows")
    columns = {str(key).strip().lower() for _, row in rows for key in row}
    missing = [name for name in ("task", "agent", "reward") if name not in columns]
    if missing:
        raise InputError(f"{path}: missing column {', '.join(missing)}")
    trials = []
    for where, raw in rows:
        row = {str(key).strip().lower(): value for key, value in raw.items()}
        task = _text(row.get("task"))
        agent = _text(row.get("agent"))
        if not task or not agent:
            raise InputError(f"{where}: empty task or agent")
        reward_raw = row.get("reward")
        empty = reward_raw is None or (isinstance(reward_raw, str) and not reward_raw.strip())
        reward = None if empty else _number(reward_raw, where)
        valid = _flag(row.get("valid"), where)
        trial_id = _text(row.get("trial")) or where
        trials.append(
            Trial(
                agent=agent,
                task=task,
                trial=trial_id,
                reward=reward,
                valid=valid and reward is not None,
                source=where,
            )
        )
    return trials


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _flag(value: Any, where: str) -> bool:
    """Parse the optional ``valid`` column. Missing or empty means valid."""
    if value is None or isinstance(value, bool):
        return value is None or value
    if isinstance(value, int | float):
        return value != 0
    word = str(value).strip().lower()
    if not word or word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise InputError(f"{where}: valid must be true or false, not {value!r}")
