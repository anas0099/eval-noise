"""Reading Harbor job directories, CSV, JSON Lines and JSON."""

from __future__ import annotations

import json
import shutil

import pytest

from eval_noise.loaders import harbor_trial, load_results
from eval_noise.model import InputError, resolve_agent


def test_harbor_job_directory(fixtures):
    loaded = load_results([fixtures / "harbor" / "two-agents"])
    trials = loaded.trials
    assert len(trials) == 24
    assert {t.agent for t in trials} == {"terminus-2__model-a", "terminus-2__model-b"}
    assert {t.task for t in trials} == {"fix-permissions", "parse-logs", "build-cache", "merge-csv"}
    assert loaded.sources[0].kind == "harbor"
    assert loaded.sources[0].trials == 24
    assert loaded.skipped == []
    # Trial names come from Harbor, and the output is sorted.
    assert all("__" in t.trial for t in trials)
    assert trials == sorted(trials, key=lambda t: (t.agent, t.task, t.trial))


def test_harbor_skips_files_inside_a_trial_directory(fixtures):
    # fix-permissions__G8GP38g/artifacts/logs/result.json looks like a trial result, but
    # it sits inside a trial directory, where the agent can write.
    trials = load_results([fixtures / "harbor" / "two-agents"]).trials
    assert "planted-by-agent" not in {t.task for t in trials}


def test_harbor_reward_validity(fixtures):
    trials = load_results([fixtures / "harbor" / "two-agents"]).trials
    by_error = {t.error: t for t in trials if t.error}
    rate_limited = by_error["ApiRateLimitError"]
    assert rate_limited.reward == 1.0
    assert not rate_limited.valid  # graded, but Harbor does not count the reward
    timed_out = by_error["AgentTimeoutError"]
    assert timed_out.reward == 0.0
    assert timed_out.valid  # a timeout is a real failure and counts
    no_env = by_error["EnvironmentStartTimeoutError"]
    assert no_env.reward is None
    assert not no_env.valid
    assert sum(not t.valid for t in trials) == 2


def test_harbor_legacy_files_without_reward_valid(fixtures):
    loaded = load_results([fixtures / "harbor" / "legacy"])
    validity = {t.task: t.valid for t in loaded.trials}
    assert validity == {"fix-permissions": True, "parse-logs": True, "build-cache": False}
    assert len(loaded.skipped) == 2
    assert any("not valid JSON" in s for s in loaded.skipped)
    assert any("not a Harbor trial result" in s for s in loaded.skipped)


def test_harbor_policy_override_is_honored(fixtures):
    path = next((fixtures / "harbor" / "legacy").glob("build-cache__*/result.json"))
    data = json.loads(path.read_text())
    data["exception_info"]["policy_override"] = {"has_valid_reward": True}
    assert harbor_trial(data, "x").valid


def test_harbor_step_exceptions_and_odd_shapes():
    base = {
        "task_name": "t",
        "trial_name": "t__1",
        "agent_info": {"name": "oracle", "model_info": None},
        "verifier_result": {"rewards": {"reward": 1}},
        "step_results": [{"exception_info": {"exception_type": "VerifierTimeoutError"}}],
    }
    trial = harbor_trial(base, "x")
    assert (trial.agent, trial.reward, trial.error) == ("oracle", 1.0, "VerifierTimeoutError")
    assert not trial.valid  # a step's exception voids the reward, as in Harbor
    odd = {"task_name": "t", "agent_info": "?", "verifier_result": [], "step_results": {}}
    trial = harbor_trial(odd, "x")
    assert (trial.agent, trial.reward, trial.valid) == ("unknown", None, False)
    with pytest.raises(InputError, match="no task_name"):
        harbor_trial({"task_name": "", "agent_info": {}}, "x")


def test_harbor_single_trial_file(fixtures):
    path = next((fixtures / "harbor" / "two-agents").glob("merge-csv__*/result.json"))
    loaded = load_results([path])
    assert len(loaded.trials) == 1
    assert loaded.trials[0].task == "merge-csv"


def test_harbor_job_level_result_file_is_refused(fixtures):
    with pytest.raises(InputError, match="pass the job directory"):
        load_results([fixtures / "harbor" / "two-agents" / "result.json"])


def test_harbor_job_level_result_with_embedded_trials(fixtures, tmp_path):
    job = json.loads((fixtures / "harbor" / "two-agents" / "result.json").read_text())
    trials = [
        json.loads(p.read_text())
        for p in sorted((fixtures / "harbor" / "two-agents").glob("*/result.json"))
    ]
    job["trial_results"] = trials
    path = tmp_path / "result.json"
    path.write_text(json.dumps(job))
    assert len(load_results([path]).trials) == 24


def test_harbor_several_rewards(fixtures):
    path = fixtures / "harbor" / "multi-reward"
    with pytest.raises(InputError, match="choose one with --reward-key"):
        load_results([path])
    assert load_results([path], reward_key="tests_passed").trials[0].reward == 0.75
    with pytest.raises(InputError, match="no reward named 'score'"):
        load_results([path], reward_key="score")


def test_harbor_oracle_and_nop_labels(fixtures):
    agents = {t.agent for t in load_results([fixtures / "harbor" / "oracle-nop"]).trials}
    assert agents == {"oracle", "nop"}


def test_csv_and_jsonl_agree(fixtures):
    csv_trials = load_results([fixtures / "generic" / "results.csv"]).trials
    jsonl_trials = load_results([fixtures / "generic" / "results.jsonl"]).trials

    def key(trials):
        return [(t.agent, t.task, t.trial, t.reward, t.valid) for t in trials]

    assert key(csv_trials) == key(jsonl_trials)
    assert len(csv_trials) == 12
    invalid = [(t.agent, t.task, t.reward) for t in csv_trials if not t.valid]
    assert invalid == [("alpha", "t3", 0.0), ("beta", "t2", None)]


def test_json_list_and_tsv(tmp_path):
    rows = [
        {"task": "a", "agent": "x", "reward": 1},
        {"task": "a", "agent": "x", "reward": 0.5},
    ]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    (tmp_path / "rows.tsv").write_text("Task\tAgent\tReward\na\tx\t1\na\tx\t0.5\n")
    for name in ("rows.json", "rows.tsv"):
        trials = load_results([tmp_path / name]).trials
        assert [t.reward for t in trials] == [1.0, 0.5]
        assert len({t.trial for t in trials}) == 2  # ids made from file and line


def test_content_sniffing_without_a_known_suffix(tmp_path):
    path = tmp_path / "results.txt"
    path.write_text('{"task": "a", "agent": "x", "reward": 1}\n')
    loaded = load_results([path])
    assert loaded.sources[0].kind == "jsonl"
    assert loaded.trials[0].reward == 1.0


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("missing.csv", "task,agent\nt1,x\n", "missing column reward"),
        ("reward.csv", "task,agent,reward\nt1,x,abc\n", r"reward.csv:2: reward 'abc'"),
        ("nan.csv", "task,agent,reward\nt1,x,nan\n", "not a finite number"),
        ("valid.csv", "task,agent,reward,valid\nt1,x,1,maybe\n", "valid must be true or false"),
        ("empty.csv", "", "empty file"),
        ("header.csv", "task,agent,reward\n", "no rows"),
        ("blank.csv", "task,agent,reward\n,x,1\n", "empty task or agent"),
        ("bad.jsonl", '{"task": "t1"\n', r"bad.jsonl:1: not valid JSON"),
        ("list.jsonl", "[1, 2]\n", "expected a JSON object"),
        ("other.json", '{"hello": 1}', "not a Harbor result.json"),
    ],
)
def test_bad_generic_input(tmp_path, name, text, message):
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(InputError, match=message):
        load_results([path])


def test_missing_and_empty_paths(tmp_path):
    with pytest.raises(InputError, match="no such file"):
        load_results([tmp_path / "nope"])
    with pytest.raises(InputError, match=r"no Harbor trial result\.json"):
        load_results([tmp_path])


def test_the_same_trial_twice_is_an_error(fixtures, tmp_path):
    with pytest.raises(InputError, match="appears twice"):
        load_results([fixtures / "generic" / "results.csv", fixtures / "generic" / "results.csv"])
    copy = tmp_path / "copy"
    shutil.copytree(fixtures / "harbor" / "two-agents", copy)
    with pytest.raises(InputError, match="appears twice"):
        load_results([fixtures / "harbor" / "two-agents", copy])


def test_several_inputs_are_combined(fixtures):
    loaded = load_results([fixtures / "harbor" / "two-agents", fixtures / "harbor" / "oracle-nop"])
    assert len(loaded.sources) == 2
    assert len({t.agent for t in loaded.trials}) == 4


def test_resolve_agent():
    labels = ["terminus-2__model-a", "terminus-2__model-b", "oracle"]
    assert resolve_agent("terminus-2__model-a", labels) == "terminus-2__model-a"
    assert resolve_agent("model-b", labels) == "terminus-2__model-b"
    assert resolve_agent("ORACLE", labels) == "oracle"
    with pytest.raises(InputError, match="ambiguous"):
        resolve_agent("terminus-2", labels)
    with pytest.raises(InputError, match="no agent 'model-c'"):
        resolve_agent("model-c", labels)
