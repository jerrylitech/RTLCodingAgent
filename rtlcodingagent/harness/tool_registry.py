"""Tool registry: every tool returns the same envelope, whatever backend implements it."""

from __future__ import annotations

import json

from rtlcodingagent.harness.tool_call_schema import ToolCall, ToolReturn
from rtlcodingagent.sandbox.client import Sandbox

_SB = Sandbox()


def _wrap(call: ToolCall, fn, kwargs: dict) -> ToolReturn:
    try:
        result = fn(**kwargs)
        metrics = result.__dict__
        return ToolReturn(
            id=call.id,
            name=call.name,
            status="ok",
            content=json.dumps(metrics),
            metrics=metrics,
            semantic_mode=getattr(result, "semantic_mode", ""),
        )
    except Exception as exc:  # noqa: BLE001 - tool failures go back to the agent as error returns
        return ToolReturn(id=call.id, name=call.name, status="error", content=str(exc))


def _task_top(task: dict | None) -> str:
    if not task:
        return "dut"
    info = task.get("extra_info") or {}
    return str(info.get("top") or info.get("module") or "dut")


def _sources_from_args(args: dict) -> dict[str, str]:
    raw = args.get("sources")
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    if isinstance(args.get("code"), str):
        return {"dut.v": args["code"]}
    return {}


def execute(call: ToolCall, task: dict | None = None) -> ToolReturn:
    if call.name == "lint":
        return ToolReturn(id=call.id, name=call.name, status="error", content="unknown tool")
    args = dict(call.arguments or {})
    if call.name not in {"compile", "sim", "ppa"}:
        return ToolReturn(id=call.id, name=call.name, status="error", content="unknown tool")
    sources = _sources_from_args(args)
    top = str(args.get("top") or _task_top(task))
    if call.name == "compile":
        if not sources:
            return ToolReturn(id=call.id, name=call.name, status="error", content="sources or code required")
        return _wrap(call, _SB.compile, {"sources": sources, "top": top})
    if call.name == "ppa":
        if not sources:
            return ToolReturn(id=call.id, name=call.name, status="error", content="sources or code required")
        ppa_target = ((task or {}).get("extra_info") or {}).get("ppa") or {}
        kwargs = {
            "sources": sources,
            "top": top,
            "clock_ns": float(args.get("clock_ns") or ppa_target.get("clock_ns", 10.0)),
            "liberty": str(args.get("liberty") or ppa_target.get("liberty", "nangate45")),
        }
        return _wrap(call, _SB.ppa, kwargs)
    # sim: always pin the hidden task testbench when task context is available so the
    # model cannot overwrite or omit test_dut.py; never expose testbench source in returns.
    if task is not None:
        gt = (task.get("reward_model") or {}).get("ground_truth")
        if gt:
            sources["test_dut.py"] = str(gt)
    has_tb = any(k.startswith("test") and k.endswith(".py") for k in sources)
    if not sources or not has_tb:
        return ToolReturn(
            id=call.id,
            name=call.name,
            status="error",
            content="sim requires a test*.py testbench or a task with ground_truth",
        )
    sim_kwargs = {
        "sources": sources,
        "top": top,
        "simulator": str(args.get("simulator") or "icarus"),
    }
    return _wrap(call, _SB.sim, sim_kwargs)
