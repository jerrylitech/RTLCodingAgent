import json
import subprocess
from types import SimpleNamespace

import pytest

from rtlcodingagent.data import grade_difficulty, teacher_sft
from rtlcodingagent.data.task_difficulty import difficulty_route
from rtlcodingagent.data.task_split import SEED, assign_split
from rtlcodingagent.harness import agent_loop


def _rec(rid: str) -> dict:
    # split_group keyed on rid lets us pick train vs val/test deterministically via assign_split
    return {
        "id": rid,
        "split_group": f"grp-{rid}",
        "source": "unit",
        "spec": f"spec for {rid}",
        "tb": "cocotb tb",
        "module": "top",
        "rtl": "module top; endmodule",
        "port_meta": [],
    }


def _trace(rtl: str, passed: bool, reasoning: str = "think"):
    return SimpleNamespace(
        final_rtl=rtl if rtl else "",
        gate="sim_pass" if passed else "syntax",
        final_reasoning=reasoning,
        messages=[],
        turns=[],
    )


def test_sampling_plan_defaults_and_local_test():
    p = grade_difficulty.SamplingPlan()
    assert (p.samples, p.temperature, p.top_p) == (8, 0.8, 0.8)
    assert p.scheme == "pass@8"
    lp = grade_difficulty.SamplingPlan.local_test()
    assert (lp.samples, lp.temperature, lp.top_p) == (2, 0.8, 0.8)


def test_grade_task_pass8_pass2_and_example_routing():
    seen_kwargs = []

    def fake_run(client, model, task, **kwargs):
        seen_kwargs.append(kwargs)
        idx = len(seen_kwargs)
        return _trace("module top; endmodule", idx not in (2, 4, 6))  # 8 samples -> 5 pass

    plan = grade_difficulty.SamplingPlan()
    ex = grade_difficulty.load_example_task()
    grade = grade_difficulty.grade_task(None, "Qwen/Qwen3.5-9B", ex, plan=plan, run_fn=fake_run)
    assert grade["samples"] == 8 and grade["passes"] == 5
    assert grade["difficulty"] == "medium" and grade["route"] == "rl"
    assert all(k["temperature"] == 0.8 and k["top_p"] == 0.8 for k in seen_kwargs)

    # Exact Pass@8 boundary cases: 1/8 hard, 2/8 medium, 6/8 medium, 7/8 easy
    for target_passes, expected in ((1, "hard"), (2, "medium"), (6, "medium"), (7, "easy")):
        counter = {"n": 0}

        def scripted_run(client, model, task, _tp=target_passes, _c=counter, **kwargs):
            _c["n"] += 1
            return _trace("module top; endmodule", _c["n"] <= _tp)

        g = grade_difficulty.grade_task(None, "m", ex, plan=plan, run_fn=scripted_run)
        assert g["difficulty"] == expected and g["route"] == difficulty_route(expected)

    # Local Pass@2: 2 easy, 1 medium, 0 hard
    lp = grade_difficulty.SamplingPlan.local_test()
    for target_passes, expected in ((2, "easy"), (1, "medium"), (0, "hard")):
        counter = {"n": 0}

        def local_run(client, model, task, _tp=target_passes, _c=counter, **kwargs):
            _c["n"] += 1
            return _trace("module top; endmodule", _c["n"] <= _tp)

        g = grade_difficulty.grade_task(None, "m", ex, plan=lp, run_fn=local_run)
        assert (g["difficulty"], g["samples"]) == (expected, 2)


def test_select_hard_records_train_only():
    recs = []
    grades = {}
    train_hard = val_hard = 0
    for i in range(80):
        rec = _rec(f"h-{i}")
        split = assign_split(rec, SEED)
        diff = "hard" if i % 2 == 0 else "medium"
        grades[rec["id"]] = {"difficulty": diff, "route": difficulty_route(diff)}
        recs.append(rec)
        if diff == "hard" and split == "train":
            train_hard += 1
        elif diff == "hard":
            val_hard += 1
    assert train_hard > 0 and val_hard > 0
    selected = teacher_sft.select_hard_records(recs, grades, split="train")
    assert len(selected) == train_hard
    assert all(assign_split(r, SEED) == "train" for r in selected)


def test_generate_teacher_sft_multi_teacher_fallback_and_drop_unsolved(monkeypatch):
    monkeypatch.delenv("TEACHER_EXTRA_BODY", raising=False)
    recs = [_rec("hard-ok1"), _rec("hard-fallback"), _rec("hard-unsolved")]
    seen_bodies = []
    fail_map = {
        ("hard-ok1", "qwen4-max"): [False, True],
        ("hard-fallback", "qwen4-max"): [False, False],
        ("hard-fallback", "qwen3.7-plus"): [True],
        ("hard-unsolved", "qwen4-max"): [False, False],
        ("hard-unsolved", "qwen3.7-plus"): [False, False],
    }
    counters = {k: 0 for k in fail_map}

    def fake_run(client, model, task, max_turns=8, extra_body=None):
        tid = task["extra_info"]["id"]
        key = (tid, model)
        seen_bodies.append(extra_body)
        outcomes = fail_map[key]
        ok = outcomes[counters[key] % len(outcomes)]
        counters[key] += 1
        tr = _trace(f"module {tid.replace('-', '_')}; endmodule" if ok else "bad", ok)
        tr.messages = [
            {"role": "user", "content": "spec"},
            {"role": "assistant", "content": "", "reasoning_content": "deep think"},
        ]
        tr.final_reasoning = "final think"
        return tr

    rows, stats = teacher_sft.generate_teacher_sft(
        recs,
        ["qwen4-max", "qwen3.7-plus"],
        client=object(),
        samples_per_task=1,
        attempts_per_teacher=2,
        verify_fn=lambda rtl, rec: "bad" not in rtl and bool(rtl),
        run_fn=fake_run,
    )
    assert stats["hard_tasks"] == 3
    assert stats["solved_tasks"] == 2
    assert stats["dropped_tasks"] == 1
    assert stats["dropped_task_ids"] == ["hard-unsolved"]
    assert stats["teacher_counts"]["qwen4-max"] == 1
    assert stats["teacher_counts"]["qwen3.7-plus"] == 1
    assert {r["task_id"] for r in rows} == {"hard-ok1", "hard-fallback"}
    assert all(r["teacher_model"] in {"qwen4-max", "qwen3.7-plus"} for r in rows)
    for r in rows:
        last = [m for m in r["messages"] if m["role"] == "assistant"][-1]
        assert last.get("reasoning_content")
    assert all(b and b.get("enable_thinking") is True for b in seen_bodies)


def test_cloud_teacher_client_requires_key_without_leaking(monkeypatch, tmp_path):
    monkeypatch.setenv("RTLCODINGAGENT_DOTENV", str(tmp_path / "empty.env"))
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as exc:
        teacher_sft.cloud_teacher_client()
    assert "DASHSCOPE_API_KEY" in str(exc.value)

    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-secret-test-value")
    client = teacher_sft.cloud_teacher_client()
    assert str(client.base_url).startswith(teacher_sft.DASHSCOPE_COMPATIBLE_BASE_URL)


def test_teacher_sft_dry_run_offline(capsys, monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setattr(teacher_sft, "env_value", lambda key, default="": default)
    teacher_sft.main(["--dry-run", "--grades", "/nonexistent/grades.json", "--input", "artifacts/verified.jsonl"])
    out = json.loads(capsys.readouterr().out)
    assert out["teachers"] == ["qwen4-max", "qwen3.7-plus"]
    assert out["api_key_env"] == "DASHSCOPE_API_KEY"


def test_agent_loop_passes_temperature_top_p_and_messages(monkeypatch):
    monkeypatch.setattr(agent_loop, "compute_reward", lambda rtl, task: (0.7, "sim_pass"))
    seen = {}

    class _Msg:
        content = "```verilog\nmodule m; endmodule\n```"
        tool_calls = None
        reasoning_content = "reasoning"

        def model_dump(self, exclude_none=True):
            return {"role": "assistant", "content": self.content}

    class _Comp:
        def create(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=_Msg())])

    client = SimpleNamespace(chat=SimpleNamespace(completions=_Comp()))
    task = {
        "prompt": [{"role": "user", "content": "make m"}],
        "reward_model": {"ground_truth": "tb"},
        "extra_info": {"instance_id": "inst-9"},
    }
    trace = agent_loop.run_episode(
        client, "Qwen/Qwen3.5-9B", task, extra_body={"enable_thinking": True}, temperature=0.8, top_p=0.8
    )
    assert seen["temperature"] == 0.8 and seen["top_p"] == 0.8
    assert seen["extra_body"] == {"enable_thinking": True}
    assert trace.task_id == "inst-9"
    assert trace.messages[-1]["reasoning_content"] == "reasoning"
    assert "module m" in trace.final_rtl


def test_make_mopd_disabled_by_default_and_local_pass2_make_target():
    proc = subprocess.run(["make", "train-mopd"], capture_output=True, text=True, check=True)
    assert "MOPD disabled by default" in proc.stdout
    plan = subprocess.run(["make", "-n", "train-pipeline"], capture_output=True, text=True, check=True)
    assert "swift_sft.sh" in plan.stdout and "grpo.yaml" in plan.stdout
    assert "swift.cli.export" in plan.stdout
    assert plan.stdout.index("swift_sft.sh") < plan.stdout.index("swift.cli.export") < plan.stdout.index("grpo.yaml")
    assert "opd.yaml" not in plan.stdout


def test_dotenv_fallback_for_teacher_key_and_student_client(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DASHSCOPE_API_KEY='dummy-test-key-123'\n"
        "STUDENT_BASE_URL=http://127.0.0.1:19999/v1\n"
        "STUDENT_MODEL=Qwen/Qwen3.5-9B\n"
    )
    monkeypatch.setenv("RTLCODINGAGENT_DOTENV", str(env_file))
    for k in ("DASHSCOPE_API_KEY", "STUDENT_BASE_URL", "VLLM_BASE_URL", "SMOKE_MODEL_BASE_URL"):
        monkeypatch.delenv(k, raising=False)

    client = teacher_sft.cloud_teacher_client()
    assert client.api_key == "dummy-test-key-123"
    sc = grade_difficulty.student_client()
    assert str(sc.base_url).startswith("http://127.0.0.1:19999/v1")
    # Shell env still wins over .env
    monkeypatch.setenv("DASHSCOPE_API_KEY", "shell-wins-key")
    assert teacher_sft.cloud_teacher_client().api_key == "shell-wins-key"


def test_select_hard_records_ignores_non_student_record_difficulty():
    recs = [_rec(f"h-{i}") for i in range(80)]
    recs_with_teacher_label = [{**r, "difficulty": "hard", "eval_pass_rate": 0.0} for r in recs]
    assert teacher_sft.select_hard_records(recs_with_teacher_label, {}) == []


def test_grpo_config_uses_real_staleness4_and_group_bound_mix():
    import pathlib

    import yaml

    cfg = yaml.safe_load(pathlib.Path("rtlcodingagent/train/configs/grpo.yaml").read_text(encoding="utf-8"))
    assert cfg["trainer"]["use_v1"] is True
    v1 = cfg["trainer"]["v1"]
    assert v1["trainer_mode"] == "colocate_async"
    assert v1["sampler"]["max_off_policy_threshold"] == 4
    assert v1["sampler"]["max_off_policy_strategy"] == "drop"
    rollout = cfg["actor_rollout_ref"]["rollout"]
    assert rollout["mode"] == "async"
    assert "loop" not in rollout["agent"]
    actor = cfg["actor_rollout_ref"]["actor"]
    assert actor["use_rollout_log_probs"] is True and actor["loss_agg_mode"] == "prompt-mean"
    assert cfg["algorithm"]["filter_groups"]["enable"] is True
    assert cfg["algorithm"]["group_advantage_by_harness"] is False
    assert cfg["reward"]["custom_reward_function"]["name"] == "compute_score"


def test_grade_task_counts_runner_errors_as_non_pass():
    from rtlcodingagent.data.grade_difficulty import SamplingPlan, grade_task
    from rtlcodingagent.data.task_difficulty import classify_sample_difficulty

    def flaky_runner(*args, **kwargs):
        flaky_runner.calls = getattr(flaky_runner, "calls", 0) + 1
        if flaky_runner.calls % 2 == 1:
            raise RuntimeError("boom")
        return _trace("module m; endmodule", True)

    flaky_runner.calls = 0
    rec = {"id": "sc-test-err", "module": "m", "spec": "spec", "tb": "tb"}
    grade = grade_task(
        client=object(),
        model="Qwen/Qwen3.5-9B",
        rec=rec,
        plan=SamplingPlan(samples=3),
        run_fn=flaky_runner,
    )
    assert grade["samples"] == 3
    assert grade["errors"] == 2
    assert grade["passes"] == 1
    assert grade["scheme"] == "pass@3"
    assert grade["difficulty"] == classify_sample_difficulty(1, 3) == "medium"
    assert grade["route"] == "rl"
    assert classify_sample_difficulty(0, 3) == "hard"
    assert classify_sample_difficulty(3, 3) == "easy"


def test_grade_main_never_reuses_or_accepts_errored_grades(tmp_path, monkeypatch):
    recs = [
        {"id": "t-clean", "module": "m", "spec": "s", "tb": "tb"},
        {"id": "t-flaky", "module": "m", "spec": "s", "tb": "tb"},
    ]
    in_path = tmp_path / "verified.jsonl"
    in_path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    out_path = tmp_path / "task_grades.json"
    out_path.write_text(
        json.dumps(
            {
                "t-clean": {"difficulty": "medium", "errors": 0},
                "t-flaky": {"difficulty": "hard", "errors": 3},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(grade_difficulty, "SUMMARY_OUTPUT", tmp_path / "summary.json")
    fake_client = SimpleNamespace(base_url="http://test/v1", timeout=None, max_retries=0)
    monkeypatch.setattr(grade_difficulty, "student_client", lambda: fake_client)

    calls: list[str] = []

    def fake_grade(client, model, rec, **kwargs):
        prior_for_task = calls.count(rec["id"])
        calls.append(rec["id"])
        errored = rec["id"] == "t-flaky" and prior_for_task < 2
        return {
            "passes": 0 if errored else 2,
            "samples": 3,
            "errors": 3 if errored else 0,
            "pass_rate": 0.0 if errored else 2 / 3,
            "difficulty": "hard" if errored else "medium",
            "route": "sft" if errored else "rl",
        }

    monkeypatch.setattr(grade_difficulty, "grade_task", fake_grade)
    monkeypatch.setenv("DIFFICULTY_SAMPLES", "3")
    grade_difficulty.main(
        ["--input", str(in_path), "--output", str(out_path), "--skip-existing", "--workers", "1"]
    )
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert calls.count("t-clean") == 0
    assert calls.count("t-flaky") == 3
    assert saved["t-flaky"]["errors"] == 0 and saved["t-flaky"]["route"] == "rl"

    def always_fail(client, model, rec, **kwargs):
        return {
            "passes": 0,
            "samples": 3,
            "errors": 3,
            "pass_rate": 0.0,
            "difficulty": "hard",
            "route": "sft",
        }

    out_path.unlink()
    monkeypatch.setattr(grade_difficulty, "grade_task", always_fail)
    with pytest.raises(SystemExit):
        grade_difficulty.main(["--input", str(in_path), "--output", str(out_path), "--workers", "1"])
