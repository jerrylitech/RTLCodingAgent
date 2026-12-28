"""Multi-turn agent loop: model proposes tool calls, harness executes, observations feed back.

Interface is compatible with verl's agent-loop rollout: run_episode returns an EpisodeTrace
whose final_rtl and reward are consumed by the trainer.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, cast

from openai import OpenAI

from rtlcodingagent.harness.tool_call_schema import TOOL_SCHEMAS, EpisodeTrace, ToolCall
from rtlcodingagent.harness.tool_registry import execute
from rtlcodingagent.train.reward import compute_reward

SYSTEM = (
    "You are an RTL design agent. Emit Verilog (or SystemVerilog) for the specification. "
    "Match the exact module name and port names, widths and directions given in the specification. "
    "Tools compile, sim and ppa take `sources` as an object mapping filenames to code "
    '(example: {"dut.v": "module ..."}) or a `code` string, plus optional `top` (module name). '
    "The hidden testbench is supplied automatically by sim; do not write your own testbench. "
    "Always verify your module by calling the sim tool before finishing, iterate on any errors "
    "until sim passes, then reply with the final Verilog module in one verilog code block."
)


_RTL_FENCE = re.compile(r"```(?:[A-Za-z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)
_JSON_CANDIDATE = re.compile(r"<tool_call>(.*?)</tool_call>|```(?:json)?\s*\n(.*?)```", re.DOTALL)
_TOOL_NAMES = {"compile", "sim", "ppa"}


def extract_rtl(text: str) -> str:
    blocks = _RTL_FENCE.findall(text)
    for block in blocks:
        if "module" in block:
            return block.strip() + "\n"
    return (blocks[0] if blocks else text).strip() + "\n"


def extract_content_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    decoder = json.JSONDecoder()
    for m in _JSON_CANDIDATE.finditer(text):
        blob = (m.group(1) or m.group(2) or "").strip()
        pos = 0
        while pos < len(blob):
            start = blob.find("{", pos)
            if start < 0:
                break
            try:
                obj, end = decoder.raw_decode(blob[start:])
            except json.JSONDecodeError:
                pos = start + 1
                continue
            pos = start + end
            if isinstance(obj, dict) and obj.get("name") in _TOOL_NAMES:
                args = obj.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))
    return calls


def run_episode(
    client: OpenAI,
    model: str,
    task: dict,
    max_turns: int = 6,
    extra_body: dict | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    early_stop_on_sim: bool = False,
) -> EpisodeTrace:
    extra = task.get("extra_info") or {}
    task_id = str(extra.get("id") or extra.get("instance_id") or task.get("id") or "")
    trace = EpisodeTrace(task_id=task_id, harness="rtlcodingagent")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task["prompt"][0]["content"]},
    ]
    last_candidate = ""
    sim_verified_rtl = ""
    for turn_idx in range(max_turns):
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": cast(Any, messages),
            "tools": cast(Any, TOOL_SCHEMAS),
            "extra_body": extra_body or {},
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        resp = client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        reasoning = (
            getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
        )
        dumped = msg.model_dump(exclude_none=True)
        dumped.pop("reasoning", None)
        if reasoning:
            dumped["reasoning_content"] = reasoning
        pending: list[tuple[str, str, str]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.type == "function":
                    pending.append((tc.id or uuid.uuid4().hex, tc.function.name, tc.function.arguments or "{}"))
        else:
            fallback = extract_content_tool_calls(msg.content or "")
            if fallback:
                synth: list[dict[str, Any]] = []
                for name, args in fallback:
                    tid = uuid.uuid4().hex
                    raw = json.dumps(args)
                    synth.append(
                        {"id": tid, "type": "function", "function": {"name": name, "arguments": raw}}
                    )
                    pending.append((tid, name, raw))
                dumped = {"role": "assistant", "content": "", "tool_calls": synth}
        messages.append(dumped)
        if not pending:
            content = msg.content or ""
            trace.final_rtl = (
                extract_rtl(content)
                if "```" in content and "module" in extract_rtl(content)
                else (last_candidate or extract_rtl(content))
            )
            trace.final_reasoning = reasoning
            sim_ok_for_final = bool(
                sim_verified_rtl and trace.final_rtl.strip() == sim_verified_rtl.strip()
            )
            if sim_ok_for_final or turn_idx >= max_turns - 1:
                break
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Call the sim tool now with your Verilog module in `sources` (and `top` set to "
                        "the top module name) to verify it against the hidden testbench, then fix any errors."
                    ),
                }
            )
            continue
        batch = len(trace.turns)
        for tc_id, fname, raw_args in pending:
            try:
                arguments = json.loads(raw_args or "{}")
                if not isinstance(arguments, dict):
                    raise TypeError("arguments must be a JSON object")
                call = ToolCall(
                    id=tc_id,
                    name=cast(Any, fname),
                    arguments=arguments,
                )
            except Exception as exc:  # noqa: BLE001 - invalid model calls go back as tool errors
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": json.dumps({"error": f"invalid tool call: {exc}"}),
                    }
                )
                continue
            src = arguments.get("sources")
            call_candidate = last_candidate
            if isinstance(src, dict):
                for src_name, src_code in src.items():
                    if str(src_name).endswith((".v", ".sv")) and not str(src_name).startswith("test"):
                        last_candidate = str(src_code)
                        call_candidate = last_candidate
            elif isinstance(arguments.get("code"), str):
                last_candidate = arguments["code"]
                call_candidate = last_candidate
            try:
                ret = execute(call, task=task)
                ret_payload = ret.model_dump()
                ret_content = ret.content
                if call.name == "sim" and ret_payload.get("metrics", {}).get("passed"):
                    sim_verified_rtl = call_candidate
            except Exception as exc:  # noqa: BLE001 - sandbox/tool errors go back to the model
                ret_payload = {"error": f"{type(exc).__name__}: {exc}"}
                ret_content = json.dumps(ret_payload)
            trace.turns.append(
                {
                    "call": call.model_dump(),
                    "return": ret_payload,
                    "reasoning": reasoning,
                    "batch": batch,
                }
            )
            messages.append({"role": "tool", "tool_call_id": tc_id, "content": ret_content})
        if early_stop_on_sim and sim_verified_rtl:
            trace.final_rtl = sim_verified_rtl
            trace.final_reasoning = reasoning
            break
    if not (trace.final_rtl or "").strip():
        last_assistant = next(
            (str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "assistant"),
            "",
        )
        trace.final_rtl = last_candidate or extract_rtl(last_assistant)
    trace.messages = messages
    trace.reward, trace.gate = compute_reward(trace.final_rtl, task)
    return trace
