"""Write the synthetic Harbor job in examples/job/.

Two agents (the same harness with two models, ``model-a`` and ``model-b``) each run
30 tasks 3 times. Every task has a difficulty; an agent passes a trial with
probability ``1 / (1 + exp(difficulty - skill))``. ``model-a`` is built to be a
little stronger than ``model-b``. A few trials of ``model-b`` hit API rate limits
on hard tasks and fail, which Harbor marks as invalid, and some failed trials
time out, which Harbor still counts.

The files follow Harbor's TrialResult and JobResult schemas. The output is fully
determined by SEED, so running the script again rewrites identical files.

    python examples/make_example_job.py
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import string
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SEED = 7
TASKS = [
    "archive-rotation",
    "bash-arg-parsing",
    "build-cache-repair",
    "cron-schedule-audit",
    "csv-dedupe",
    "dns-zone-check",
    "docker-healthcheck",
    "env-file-merge",
    "git-bisect-regression",
    "gzip-stream-fix",
    "http-retry-client",
    "json-schema-migrate",
    "log-anomaly-report",
    "makefile-parallel",
    "nginx-config-fix",
    "openssl-cert-chain",
    "pdf-text-extract",
    "postgres-index-tune",
    "python-packaging",
    "queue-worker-timeout",
    "regex-log-parse",
    "rust-borrow-fix",
    "sqlite-wal-recover",
    "ssh-key-rotation",
    "systemd-unit-debug",
    "tar-permissions",
    "unicode-normalize",
    "vim-macro-replay",
    "xml-to-parquet",
    "yaml-lint-repair",
]
AGENT = "terminus-2"
AGENT_VERSION = "2.0.0"
MODELS = {"model-a": 0.45, "model-b": 0.0}  # skill on the logit scale
TRIALS = 3
JOB_NAME = "2026-12-01__09-00-00"
STARTED = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)

POLICIES = {
    "AgentTimeoutError": {"should_retry": False, "should_grade": True, "has_valid_reward": True},
    "ApiRateLimitError": {"should_retry": True, "should_grade": True, "has_valid_reward": False},
    "EnvironmentStartTimeoutError": {
        "should_retry": True,
        "should_grade": False,
        "has_valid_reward": False,
    },
}
MESSAGES = {
    "AgentTimeoutError": "Agent execution timed out after 900.0 seconds",
    "ApiRateLimitError": "Rate limit exceeded: retry after 60 seconds",
    "EnvironmentStartTimeoutError": "Environment did not start within 600.0 seconds",
}


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def seconds(rng: random.Random, low: int, high: int) -> timedelta:
    """A random duration with microseconds, like real timestamps have."""
    return timedelta(seconds=rng.randint(low, high - 1), microseconds=rng.randint(1, 999_999))


def short_id(rng: random.Random) -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(rng.choice(alphabet) for _ in range(7))


def exception_info(kind: str, moment: datetime) -> dict[str, Any]:
    return {
        "exception_type": kind,
        "exception_message": MESSAGES[kind],
        "exception_traceback": (
            "Traceback (most recent call last):\n"
            '  File "/opt/harbor/src/harbor/trial/trial.py", line 1520, in run\n'
            f"harbor.errors.{kind}: {MESSAGES[kind]}\n"
        ),
        "occurred_at": stamp(moment),
        "policy": POLICIES[kind],
    }


def trial_result(
    *,
    rng: random.Random,
    jobs_dir: str,
    job_name: str,
    job_id: str,
    task: str,
    agent: str,
    model: str | None,
    provider: str | None,
    reward: float | None,
    exception: str | None,
    started: datetime,
    rewards: dict[str, float] | None = None,
    reward_valid: bool | None = None,
) -> dict[str, Any]:
    """One trial's result.json, shaped like Harbor's serialized TrialResult."""
    trial_name = f"{task[:32].rstrip('_-')}__{short_id(rng)}"
    trials_dir = f"{jobs_dir}/{job_name}"
    task_path = f"/work/tasks/{task}"
    env_ready = started + seconds(rng, 15, 40)
    setup_done = env_ready + seconds(rng, 3, 12)
    agent_done = setup_done + seconds(rng, 60, 900)
    finished = agent_done + seconds(rng, 5, 30)
    if rewards is None and reward is not None:
        rewards = {"reward": reward}
    graded = exception is None or POLICIES.get(exception, {}).get("should_grade", True)
    verifier_result = {"rewards": rewards} if (rewards is not None and graded) else None
    exceptions = [exception] if exception else []
    if reward_valid is None:
        reward_valid = bool(verifier_result and verifier_result["rewards"]) and all(
            POLICIES[e]["has_valid_reward"] for e in exceptions
        )
    model_name = f"{provider}/{model}" if provider and model else model
    return {
        "schema_version": 1,
        "id": str(uuid.UUID(int=rng.getrandbits(128), version=4)),
        "task_name": task,
        "trial_name": trial_name,
        "trial_uri": f"file://{trials_dir}/{trial_name}",
        "task_id": {"path": task_path},
        "source": None,
        "task_checksum": hashlib.sha256(task.encode()).hexdigest(),
        "config": {
            "schema_version": 1,
            "task": {
                "path": task_path,
                "git_url": None,
                "git_commit_id": None,
                "name": None,
                "ref": None,
                "overwrite": False,
                "download_dir": None,
                "source": None,
            },
            "trial_name": trial_name,
            "trials_dir": trials_dir,
            "install_only": False,
            "timeout_multiplier": 1.0,
            "agent_timeout_multiplier": None,
            "verifier_timeout_multiplier": None,
            "agent_setup_timeout_multiplier": None,
            "environment_build_timeout_multiplier": None,
            "agent": {
                "name": agent,
                "import_path": None,
                "model_name": model_name,
                "base_url": None,
                "model_api_key_name": None,
                "model_api_format": None,
                "skip_model_parsing": False,
                "n_concurrent": None,
                "concurrency_group": None,
                "skills": [],
                "override_timeout_sec": None,
                "override_setup_timeout_sec": None,
                "max_timeout_sec": None,
                "resume_trajectory": False,
                "load_trajectory": None,
                "extra_allowed_hosts": [],
                "kwargs": {},
                "mcp_servers": [],
            },
            "user_agent": None,
            "environment": {
                "type": "docker",
                "import_path": None,
                "force_build": False,
                "delete": True,
                "stream": False,
                "record": False,
                "cpu_enforcement_policy": "auto",
                "memory_enforcement_policy": "auto",
                "override_cpus": None,
                "override_memory_mb": None,
                "override_storage_mb": None,
                "override_gpus": None,
                "override_tpu": None,
                "mounts": None,
                "extra_docker_compose": [],
                "kwargs": {},
                "extra_allowed_hosts": [],
            },
            "verifier": {
                "override_timeout_sec": None,
                "max_timeout_sec": None,
                "disable": False,
            },
            "override_error_policy": {},
            "artifacts": [],
            "extra_instruction_paths": [],
            "extra_instructions": [],
            "job_id": job_id,
            "source_trial": None,
        },
        "agent_info": {
            "name": agent,
            "version": "1.0.0" if model is None else AGENT_VERSION,
            "model_info": {"name": model, "provider": provider} if model else None,
        },
        "agent_result": None
        if model is None
        else {
            "n_input_tokens": rng.randint(20_000, 400_000),
            "n_cache_tokens": 0,
            "n_output_tokens": rng.randint(2_000, 30_000),
            "cost_usd": None,
            "model_usage": None,
            "rollout_details": None,
            "metadata": None,
        },
        "verifier_result": verifier_result,
        "verifier_environment_mode": "shared" if verifier_result else None,
        "exception_info": exception_info(exception, agent_done) if exception else None,
        "started_at": stamp(started),
        "finished_at": stamp(finished),
        "environment_setup": {"started_at": stamp(started), "finished_at": stamp(env_ready)},
        "agent_setup": {"started_at": stamp(env_ready), "finished_at": stamp(setup_done)},
        "agent_execution": {"started_at": stamp(setup_done), "finished_at": stamp(agent_done)},
        "verifier": (
            {"started_at": stamp(agent_done), "finished_at": stamp(finished)}
            if verifier_result
            else None
        ),
        "step_results": None,
        "reward_valid": reward_valid,
    }


def job_result(
    job_id: str, results: list[dict[str, Any]], started: datetime, finished: datetime
) -> dict[str, Any]:
    """The job-level result.json: counts and per-agent stats, no trial list."""
    evals: dict[str, Any] = {}
    errored = 0
    for r in results:
        info = r["agent_info"]
        model = (info.get("model_info") or {}).get("name")
        key = f"{info['name']}__{model}__adhoc" if model else f"{info['name']}__adhoc"
        stats = evals.setdefault(
            key,
            {
                "n_trials": 0,
                "n_errors": 0,
                "metrics": [],
                "pass_at_k": {},
                "reward_stats": {},
                "exception_stats": {},
                "_rewards": [],
            },
        )
        if r["reward_valid"]:
            stats["n_trials"] += 1
            for name, value in r["verifier_result"]["rewards"].items():
                bucket = stats["reward_stats"].setdefault(name, {})
                bucket.setdefault(str(float(value)), []).append(r["trial_name"])
                stats["_rewards"].append(value)
        if r["exception_info"]:
            kind = r["exception_info"]["exception_type"]
            stats["exception_stats"].setdefault(kind, []).append(r["trial_name"])
            stats["n_errors"] += 1
            errored += 1
    for stats in evals.values():
        values = stats.pop("_rewards")
        stats["metrics"] = [{"mean": sum(values) / len(values)}] if values else []
    return {
        "schema_version": 1,
        "id": job_id,
        "started_at": stamp(started),
        "updated_at": stamp(finished),
        "finished_at": stamp(finished),
        "n_total_trials": len(results),
        "stats": {
            "n_completed_trials": len(results),
            "n_errored_trials": errored,
            "n_running_trials": 0,
            "n_pending_trials": 0,
            "n_cancelled_trials": 0,
            "n_retries": 0,
            "evals": evals,
            "n_input_tokens": None,
            "n_cache_tokens": None,
            "n_output_tokens": None,
            "cost_usd": None,
        },
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")


def main() -> None:
    rng = random.Random(SEED)
    out = Path(__file__).resolve().parent / "job"
    if out.exists():
        shutil.rmtree(out)
    job_id = str(uuid.UUID(int=rng.getrandbits(128), version=4))
    difficulty = {task: rng.gauss(0.0, 2.2) for task in TASKS}
    moment = STARTED
    results = []
    for model, skill in MODELS.items():
        for task in TASKS:
            for _ in range(TRIALS):
                moment += seconds(rng, 20, 60)
                passes = rng.random() < 1 / (1 + math.exp(difficulty[task] - skill))
                reward = 1.0 if passes else 0.0
                exception = None
                roll = rng.random()
                if model == "model-b" and difficulty[task] > 1.0 and roll < 0.3:
                    # Cut off mid-run: the verifier still grades, the run fails, and
                    # Harbor marks the reward invalid.
                    exception = "ApiRateLimitError"
                    reward = 0.0
                elif not passes and roll < 0.15:
                    exception = "AgentTimeoutError"
                elif roll > 0.995:
                    exception = "EnvironmentStartTimeoutError"
                result = trial_result(
                    rng=rng,
                    jobs_dir="/work/jobs",
                    job_name=JOB_NAME,
                    job_id=job_id,
                    task=task,
                    agent=AGENT,
                    model=model,
                    provider="example",
                    reward=reward,
                    exception=exception,
                    started=moment,
                )
                results.append(result)
                write_json(out / result["trial_name"] / "result.json", result)
    write_json(out / "result.json", job_result(job_id, results, STARTED, moment))
    print(f"wrote {len(results)} trials to {out}")


if __name__ == "__main__":
    main()
