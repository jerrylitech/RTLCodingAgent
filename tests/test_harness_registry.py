import json
import sys
import types

import pytest

from rtlcodingagent.harness import harness_registry as hr
from rtlcodingagent.harness.tool_call_schema import EpisodeTrace


def _task(agent_name: str = "mimocode-agent") -> dict:
    return {
        "agent_name": agent_name,
        "prompt": [{"role": "user", "content": "Design a mux"}],
        "reward_model": {"ground_truth": "tb"},
        "extra_info": {"id": "t-1", "top": "mux2"},
    }


def _fake_openai_client(text: str = "module mux2; endmodule"):
    calls = []

    class _Msg:
        content = text
        tool_calls = None
        reasoning_content = "plan"

        def model_dump(self, exclude_none=True):
            d = {"role": "assistant", "content": self.content}
            if exclude_none and self.reasoning_content:
                return d
            return d

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            usage = types.SimpleNamespace(prompt_tokens=12, completion_tokens=4)
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=_Msg())], usage=usage
            )

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=_Completions()))
    return client, calls


def test_mixed_harness_registry_and_rotation():
    assert set(hr.REGISTRY) == {"mimocode-agent", "codex-agent", "cc-agent"}
    assert hr.HARNESS_MIX == ("mimocode-agent", "codex-agent", "cc-agent")
    assert hr.assign_harnesses(5) == [
        "mimocode-agent", "codex-agent", "cc-agent", "mimocode-agent", "codex-agent"
    ]
    with pytest.raises(ValueError):
        hr.assign_harnesses(2, mix=())
    with pytest.raises(ValueError):
        hr.assign_harnesses(1, mix=("pi",))


def test_resolve_command_mimocode_agent_and_override(monkeypatch):
    monkeypatch.delenv("RTLCODINGAGENT_HARNESS_CMD_MIMOCODE_AGENT", raising=False)
    cmd = hr.resolve_command("mimocode-agent", "t-1", dataset_path="d.jsonl", out_dir="out")
    assert "mimoagent" in cmd
    assert "example_configs/swe_mimocode_agent.yaml" in cmd
    assert "--skip-reward" in cmd
    assert json.loads(cmd[cmd.index("--override-config") + 1]) == {
        "agent": {"type": "mimocode-agent"}
    }

    monkeypatch.setenv("RTLCODINGAGENT_HARNESS_CMD_MIMOCODE_AGENT", "echo run --flag")
    assert hr.resolve_command("mimocode-agent", "t-1") == ["echo", "run", "--flag"]

    with pytest.raises(hr.HarnessNotConfigured):
        hr.resolve_command("pi", "t-1")
    with pytest.raises(hr.HarnessNotConfigured):
        hr.resolve_command("mimoagent", "t-1")


def test_missing_mimoagent_package_raises_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "mimoagent.agents.mimocode.mimocode_agent", None)
    client, _ = _fake_openai_client()
    with pytest.raises(hr.HarnessNotConfigured) as exc:
        hr.run_mimocode_agent_episode(client, "m", _task(), max_turns=3)
    assert "mimo-oss" in str(exc.value)


def test_run_episode_dispatch_group_bound_harness(monkeypatch):
    seen = {}

    def fake_run(client, model, task, max_turns=6, **kwargs):
        seen.update({"model": model, "max_turns": max_turns, "kwargs": kwargs})
        return EpisodeTrace(task_id="t-1", final_rtl="module t; endmodule", harness="mimocode-agent")

    monkeypatch.setattr(hr, "run_mimocode_agent_episode", fake_run)
    monkeypatch.delenv("RTLCODINGAGENT_HARNESS_CMD_MIMOCODE_AGENT", raising=False)
    trace = hr.run_episode(client=object(), model="Qwen/Qwen3.5-9B", task=_task(), max_turns=5)
    assert trace.harness == "mimocode-agent"
    assert seen["max_turns"] == 5

    monkeypatch.setattr(hr, "run_cc_agent_episode", lambda *a, **k: EpisodeTrace(task_id="t-1", final_rtl="m", harness="cc-agent"))
    monkeypatch.setattr(hr, "run_codex_agent_episode", lambda *a, **k: EpisodeTrace(task_id="t-1", final_rtl="m", harness="codex-agent"))
    assert hr.run_episode(object(), "m", _task("cc-agent")).harness == "cc-agent"
    assert hr.run_episode(object(), "m", _task("codex-agent")).harness == "codex-agent"

    with pytest.raises(hr.HarnessNotConfigured):
        hr.run_episode(client=object(), model="m", task=_task("pi"))
    with pytest.raises(hr.HarnessNotConfigured):
        hr.run_episode(client=object(), model="m", task=_task("rtlcodingagent"))


def test_in_process_mimocode_episode_with_stubbed_upstream(monkeypatch):
    client, calls = _fake_openai_client()

    class _Cfg:
        def __init__(self, cwd):
            self.cwd = cwd

    class FakeLocalEnvironment:
        def __init__(self, cwd="", timeout=30, **kwargs):
            self.config = _Cfg(cwd)

    class FakeMimocodeAgent:
        def __init__(self, model, env, **kwargs):
            self.model = model
            self.env = env
            self.kwargs = kwargs
            self.messages = []
            self.seen_payload = None

        def run(self, task):
            out = self.model.query(
                [{"role": "user", "content": task, "extra": {"internal": True}}],
                tools=[{"type": "function", "function": {"name": "bash"}}],
                tool_choice="auto",
            )
            self.seen_payload = out
            import pathlib

            (pathlib.Path(self.env.config.cwd) / "dut.v").write_text(
                "module mux2(input a, output y); assign y = a; endmodule\n"
            )
            self.messages = [
                {"role": "system", "content": "core"},
                {"role": "user", "content": task},
                {"role": "assistant", "content": out.get("content") or ""},
            ]
            return "idle", "done"

    mm_root = types.ModuleType("mimoagent")
    mm_root.__path__ = []
    mods = {
        "mimoagent": mm_root,
        "mimoagent.agents": types.ModuleType("mimoagent.agents"),
        "mimoagent.agents.mimocode": types.ModuleType("mimoagent.agents.mimocode"),
        "mimoagent.agents.mimocode.mimocode_agent": types.ModuleType(
            "mimoagent.agents.mimocode.mimocode_agent"
        ),
        "mimoagent.environments": types.ModuleType("mimoagent.environments"),
        "mimoagent.environments.local": types.ModuleType("mimoagent.environments.local"),
    }
    for m in mods.values():
        m.__path__ = getattr(m, "__path__", [])
    mods["mimoagent.agents.mimocode.mimocode_agent"].MimocodeAgent = FakeMimocodeAgent
    mods["mimoagent.environments.local"].LocalEnvironment = FakeLocalEnvironment
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(hr, "compute_reward", lambda rtl, task: (0.7, "sim_pass"))

    trace = hr.run_episode(client=client, model="Qwen/Qwen3.5-9B", task=_task(), max_turns=4)
    assert trace.harness == "mimocode-agent"
    assert trace.task_id == "t-1"
    assert "module mux2" in trace.final_rtl
    assert trace.reward == 0.7 and trace.gate == "sim_pass"
    assert trace.messages[0]["role"] == "system"
    assert calls and "extra" not in calls[0]["messages"][0]


def test_run_black_box_episode_external_cli(monkeypatch, tmp_path):
    def fake_run(command, check=True, env=None):
        (tmp_path / "result.json").write_text('{"final_rtl": "module ext; endmodule"}')
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setenv("RTLCODINGAGENT_HARNESS_CMD_MIMOCODE_AGENT", "echo cli")
    monkeypatch.setattr(hr.subprocess, "run", fake_run)
    monkeypatch.setattr(hr, "compute_reward", lambda rtl, task: (0.7, "sim_pass"))
    trace = hr.run_black_box_episode(
        "mimocode-agent", client=object(), model="m", task=_task(), out_dir=str(tmp_path)
    )
    assert trace.final_rtl.strip() == "module ext; endmodule"


def test_group_binding_is_deterministic_and_consistent():
    task = {
        "prompt": [{"role": "user", "content": "spec"}],
        "extra_info": {"index": 7, "instance_id": "inst-7"},
    }
    a = hr.resolve_task_harness(task)
    b = hr.resolve_task_harness({**task, "extra_info": dict(task["extra_info"])})
    assert a == b and a in hr.HARNESS_MIX
    # Same group key always binds to one harness; different keys cover all three arms.
    seen = {hr.harness_for_group(f"g-{i}") for i in range(60)}
    assert seen == set(hr.HARNESS_MIX)
    # Explicit agent_name overrides group fallback, unknown raises.
    assert hr.resolve_task_harness({**task, "agent_name": "cc-agent"}) == "cc-agent"
    with pytest.raises(hr.HarnessNotConfigured):
        hr.resolve_task_harness({**task, "agent_name": "pi"})


@pytest.mark.parametrize("name,cfg_file", [
    ("codex-agent", "example_configs/swe_codex_agent.yaml"),
    ("cc-agent", "example_configs/swe_cc_agent.yaml"),
])
def test_resolve_command_all_whitebox_harnesses(name, cfg_file, monkeypatch):
    monkeypatch.delenv(f"RTLCODINGAGENT_HARNESS_CMD_{name.upper().replace('-', '_')}", raising=False)
    cmd = hr.resolve_command(name, "t-1")
    assert cfg_file in cmd
    assert json.loads(cmd[cmd.index("--override-config") + 1]) == {"agent": {"type": name}}


def _install_pkg_modules(monkeypatch, mapping):
    for name in list(mapping):
        parts = name.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            if parent not in mapping:
                pkg = types.ModuleType(parent)
                pkg.__path__ = []
                mapping[parent] = pkg
    for name, mod in mapping.items():
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)


def test_cc_agent_whitebox_hides_reference_tb(monkeypatch):
    seen = {}

    class Env:
        def __init__(self, cwd="", timeout=30):
            self.config = types.SimpleNamespace(cwd=cwd)

    class CleanCC:
        def __init__(self, model, env, **kwargs):
            seen["kwargs"] = kwargs
            self.env = env
            self.messages = []

        def run(self, instruction):
            import pathlib
            cwd = pathlib.Path(self.env.config.cwd)
            seen["has_tb"] = (cwd / "test_dut.py").exists()
            (cwd / "dut.v").write_text("module cc_top; endmodule\n")
            return "Idle", "done"

    local_mod = types.ModuleType("mimoagent.environments.local")
    local_mod.LocalEnvironment = Env
    cc_mod = types.ModuleType("mimoagent.agents.cc.cc_agent")
    cc_mod.CCAgent = CleanCC
    _install_pkg_modules(
        monkeypatch,
        {
            "mimoagent": types.ModuleType("mimoagent"),
            "mimoagent.environments.local": local_mod,
            "mimoagent.agents.cc.cc_agent": cc_mod,
        },
    )
    monkeypatch.setattr(hr, "compute_reward", lambda rtl, task: (0.7, "sim_pass"))
    monkeypatch.delenv("EXPOSE_TESTBENCH", raising=False)

    trace = hr.run_episode(client=object(), model="m", task=_task("cc-agent"), max_turns=3)
    assert trace.harness == "cc-agent" and trace.reward == 0.7
    assert "module cc_top" in trace.final_rtl
    assert seen["has_tb"] is False
    assert len(seen["kwargs"]["tools"]) == len(hr.CC_TOOLS)


def test_codex_agent_uses_responses_protocol_and_direct_tools(monkeypatch):
    captured = {}
    class DummyModel:
        def __init__(self):
            self.config = types.SimpleNamespace(protocol="responses")

    class FakeCodex:
        def __init__(self, model, env, **kwargs):
            captured["protocol"] = model.config.protocol
            captured["kwargs"] = kwargs
            self.cwd = env.cwd
            self.messages = []

        def run(self, instruction):
            import pathlib
            pathlib.Path(self.cwd).joinpath("dut.v").write_text("module cx; endmodule\n")
            return "Idle", "ok"

    class Env:
        def __init__(self, cwd="", timeout=30):
            self.cwd = cwd

    def fake_get_model(name, config=None, **kw):
        captured["get_model_cfg"] = config
        return DummyModel()

    mods = {
        "mimoagent": types.ModuleType("mimoagent"),
        "mimoagent.models": types.ModuleType("mimoagent.models"),
        "mimoagent.environments": types.ModuleType("mimoagent.environments"),
        "mimoagent.environments.local": types.ModuleType("mimoagent.environments.local"),
        "mimoagent.agents": types.ModuleType("mimoagent.agents"),
        "mimoagent.agents.codex": types.ModuleType("mimoagent.agents.codex"),
        "mimoagent.agents.codex.codex_agent": types.ModuleType("mimoagent.agents.codex.codex_agent"),
    }
    for k in ("mimoagent", "mimoagent.environments", "mimoagent.agents", "mimoagent.agents.codex"):
        mods[k].__path__ = []
    mods["mimoagent.models"].get_model = fake_get_model
    mods["mimoagent.environments.local"].LocalEnvironment = Env
    mods["mimoagent.agents.codex.codex_agent"].CodexAgent = FakeCodex
    for k, m in mods.items():
        monkeypatch.setitem(sys.modules, k, m)
    monkeypatch.setattr(hr, "compute_reward", lambda rtl, task: (0.7, "sim_pass"))
    monkeypatch.delenv("CODEX_AGENT_PTC", raising=False)

    client = types.SimpleNamespace(base_url="http://localhost:8000/v1", api_key="local")
    trace = hr.run_episode(client, "Qwen/Qwen3.5-9B", _task("codex-agent"))
    assert trace.harness == "codex-agent" and "module cx" in trace.final_rtl
    assert captured["protocol"] == "responses"
    assert captured["get_model_cfg"]["protocol"] == "responses"
    assert captured["kwargs"]["ptc"] is False
