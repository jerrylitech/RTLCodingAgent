import json

from rtlcodingagent.data.build_sft_views import _trajectory_messages
from rtlcodingagent.harness.tool_call_schema import EpisodeTrace, ToolCall, ToolReturn


def test_tool_call_roundtrip():
    call = ToolCall(id="1", name="sim", arguments={"sources": {"dut.v": "x"}})
    assert ToolCall.model_validate_json(call.model_dump_json()) == call


def test_tool_return_envelope():
    ret = ToolReturn(
        id="1",
        name="sim",
        status="ok",
        content=json.dumps({"passed": True}),
        metrics={"passed": True},
        semantic_mode="4-state",
    )
    d = json.loads(ret.model_dump_json())
    assert d["status"] == "ok" and d["semantic_mode"] == "4-state"


def test_trajectory_messages_keep_reasoning_and_tool_batches():
    trace = EpisodeTrace(task_id="t-1", final_rtl="module m; endmodule", final_reasoning="final think")
    for name in ("compile", "sim"):
        trace.turns.append(
            {
                "call": {"id": f"c-{name}", "name": name, "arguments": {"sources": {}}},
                "return": {"id": f"c-{name}", "name": name, "status": "ok", "content": "ok"},
                "reasoning": "plan",
                "batch": 0,
            }
        )
    messages = _trajectory_messages(trace, {"spec": "make a mux"})
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool", "assistant"]
    assert messages[1]["content"] == "plan"
    assert [c["function"]["name"] for c in messages[1]["tool_calls"]] == ["compile", "sim"]
    assert messages[-1]["content"] == "final think\n\nmodule m; endmodule"


def test_tool_registry_injects_hidden_testbench_and_top(monkeypatch):
    from types import SimpleNamespace

    from rtlcodingagent.harness import tool_registry
    from rtlcodingagent.harness.agent_loop import extract_content_tool_calls

    captured = {}

    class FakeSB:
        def sim(self, sources, top="dut", simulator="icarus"):
            captured.update(sources=sources, top=top, simulator=simulator)
            return SimpleNamespace(
                passed=True,
                tests=2,
                failures=0,
                walltime_s=0.1,
                log="ok",
                simulator=simulator,
                semantic_mode="",
                coverage=None,
            )

    monkeypatch.setattr(tool_registry, "_SB", FakeSB())
    task = {
        "reward_model": {"ground_truth": "import cocotb\n"},
        "extra_info": {"top": "sc_top", "ppa": {"clock_ns": 5.0}},
    }
    call = ToolCall(
        id="t1",
        name="sim",
        arguments={"sources": {"dut.v": "module sc_top; endmodule", "test_dut.py": "evil"}, "test": 1},
    )
    ret = tool_registry.execute(call, task=task)
    assert ret.status == "ok"
    assert captured["sources"]["test_dut.py"] == "import cocotb\n"
    assert "evil" not in captured["sources"].values()
    assert captured["top"] == "sc_top"

    text_fallback = (
        '```json\n{"name": "compile", "arguments": {"sources": {"a.v": "module a; endmodule"}}}\n```\n'
        "<tool_call>{\"name\": \"sim\", \"arguments\": {\"code\": \"module b; endmodule\"}}</tool_call>"
    )
    parsed = extract_content_tool_calls(text_fallback)
    assert [name for name, _ in parsed] == ["compile", "sim"]
    assert extract_content_tool_calls("```verilog\nmodule m(input a, output y); assign y=a; endmodule\n```") == []
