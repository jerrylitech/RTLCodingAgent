"""Mixed-harness rollout registry: group-bound mimoagent white-box harnesses.

Training mixes three white-box harnesses from XiaomiMiMo/mimoagent (`mimo-oss`
branch) following MiMo-V2.6 paper section 6.2: a single batch mixes several
harnesses, with each training sample group bound to one harness. `build_rows`
assigns each RL row one `agent_name` from `HARNESS_MIX`; since verl repeats a
row `n` times per GRPO group, all rollouts of a group run on the same harness
and group-relative advantages compare rollouts under identical tool scaffolds.

Default mix: `mimocode-agent` (chat protocol), `cc-agent` (chat protocol),
`codex-agent` (responses protocol, `ptc=False` direct tools by default so no
code-mode-host binary is downloaded). All three run against LocalEnvironment
in-process and are graded by the same RTL `compute_reward` on a hidden
reference testbench (not placed in the agent workdir unless EXPOSE_TESTBENCH=1).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shlex
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from typing import Any

from openai import OpenAI

from rtlcodingagent.env_utils import env_value
from rtlcodingagent.harness.agent_loop import extract_rtl
from rtlcodingagent.harness.tool_call_schema import EpisodeTrace
from rtlcodingagent.train.reward import compute_reward

DEFAULT_HARNESS = "mimocode-agent"
DEFAULT_MIMOCODE_CONFIG = "example_configs/swe_mimocode_agent.yaml"
HARNESS_CONFIGS: dict[str, str] = {
    "mimocode-agent": DEFAULT_MIMOCODE_CONFIG,
    "codex-agent": "example_configs/swe_codex_agent.yaml",
    "cc-agent": "example_configs/swe_cc_agent.yaml",
}
MIMOCODE_TOOLS = ("bash", "read", "write", "edit", "grep", "glob", "task")
CC_TOOLS = ("Bash", "Read", "Write", "Edit", "Grep", "Glob")
MIMOCODE_REPO_HINT = (
    "pip install 'git+https://github.com/XiaomiMiMo/mimoagent.git@mimo-oss' "
    "or clone with: git clone -b mimo-oss https://github.com/XiaomiMiMo/mimoagent"
)


class HarnessNotConfigured(RuntimeError):
    """The chosen harness is not in the registry or is not runnable here."""


@dataclass(frozen=True)
class HarnessSpec:
    name: str
    kind: str  # "white_box": loop in-process; "black_box": external CLI subprocess
    source: str
    notes: str


REGISTRY: dict[str, HarnessSpec] = {
    "mimocode-agent": HarnessSpec(
        name="mimocode-agent",
        kind="white_box",
        source="github.com/XiaomiMiMo/mimoagent (mimo-oss branch)",
        notes=(
            "MiMo-Code native white-box loop (agent.type: mimocode-agent) with "
            "bash/read/write/edit/grep/glob/task tools; OpenAI chat protocol"
        ),
    ),
    "codex-agent": HarnessSpec(
        name="codex-agent",
        kind="white_box",
        source="github.com/XiaomiMiMo/mimoagent (mimo-oss branch)",
        notes=(
            "Codex-aligned white-box loop (agent.type: codex-agent) with "
            "exec_command/apply_patch tools; OpenAI responses protocol, ptc=False default"
        ),
    ),
    "cc-agent": HarnessSpec(
        name="cc-agent",
        kind="white_box",
        source="github.com/XiaomiMiMo/mimoagent (mimo-oss branch)",
        notes=(
            "Claude-Code-aligned white-box loop (agent.type: cc-agent) with "
            "Bash/Read/Write/Edit/Grep/Glob tools and compaction; chat protocol"
        ),
    ),
}

HARNESS_MIX: tuple[str, ...] = ("mimocode-agent", "codex-agent", "cc-agent")

RESULT_CONTRACT = "result.json"


def assign_harnesses(count: int, mix: tuple[str, ...] = HARNESS_MIX) -> list[str]:
    """Deterministic per-row labels rotating over `mix`; validate mix membership."""
    if not mix:
        raise ValueError("harness mix must not be empty")
    unknown = [name for name in mix if name not in REGISTRY]
    if unknown:
        raise ValueError(f"harnesses not in registry: {unknown}")
    return [mix[i % len(mix)] for i in range(count)]


def harness_for_group(group_key: str, mix: tuple[str, ...] = HARNESS_MIX) -> str:
    """Deterministically bind a group key to one harness in `mix` (stable across runs)."""
    assign_harnesses(1, mix)
    digest = hashlib.sha256(f"rtlcodingagent-harness\0{group_key}".encode()).digest()
    return mix[int.from_bytes(digest[:8], "big") % len(mix)]


def resolve_task_harness(task: dict, mix: tuple[str, ...] = HARNESS_MIX) -> str:
    """Row `agent_name` wins (already group-bound); else bind by group key from extra_info."""
    explicit = task.get("agent_name")
    if explicit:
        if explicit not in REGISTRY:
            raise HarnessNotConfigured(
                f"row asks for unknown harness: {explicit!r}; registered: {sorted(REGISTRY)}"
            )
        return str(explicit)
    extra = task.get("extra_info") or {}
    group_key = (
        extra.get("uid")
        or extra.get("group_id")
        or extra.get("index")
        or extra.get("instance_id")
        or _task_id(task)
        or json.dumps(task.get("prompt") or [], sort_keys=True, ensure_ascii=False)
    )
    return harness_for_group(str(group_key), mix)


def resolve_command(
    name: str,
    task_id: str,
    dataset_path: str = "task.jsonl",
    out_dir: str = "out",
    config: str = "",
) -> list[str]:
    """Runnable upstream CLI command for a registered harness; env override wins."""
    if name not in REGISTRY:
        raise HarnessNotConfigured(f"unknown harness: {name}")
    env_key = f"RTLCODINGAGENT_HARNESS_CMD_{name.upper().replace('-', '_')}"
    override = os.environ.get(env_key, "")
    if override:
        return shlex.split(override)
    cfg_env = f"{name.upper().replace('-', '_')}_CONFIG"
    cfg = config or os.environ.get(cfg_env, "") or HARNESS_CONFIGS[name]
    command = [
        "uv",
        "run",
        "mimoagent",
        "-c",
        cfg,
        "--dataset",
        dataset_path,
        "--slice",
        "0:1",
        "-o",
        out_dir,
        "--skip-reward",
        "--override-config",
        json.dumps({"agent": {"type": name}}),
    ]
    env_class = os.environ.get("MIMOAGENT_ENVIRONMENT_CLASS", "")
    if env_class:
        command += ["--environment-class", env_class]
    return command


def collect_result(out_dir: str) -> str:
    """Read final_rtl from the external CLI adapter result contract file."""
    result_file = pathlib.Path(out_dir) / RESULT_CONTRACT
    if not result_file.exists():
        raise HarnessNotConfigured(
            f"harness output {result_file} missing: external CLI adapters must map their "
            f"trajectory to {RESULT_CONTRACT} with key 'final_rtl'"
        )
    return str(json.loads(result_file.read_text()).get("final_rtl", ""))


@dataclass
class _MimocodeModelConfig:
    model_name: str
    model_kwargs: dict[str, Any]
    protocol: str = "chat"


@dataclass
class _TokenStats:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_creation_tokens
        )


def _openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop mimoagent-local bookkeeping keys while keeping OpenAI message fields."""
    keep = {"role", "content", "tool_calls", "tool_call_id", "name", "reasoning_content"}
    cleaned = []
    for msg in messages:
        row = {k: v for k, v in msg.items() if k in keep and v is not None}
        calls = []
        for tc in row.get("tool_calls") or []:
            fn = dict(tc.get("function") or {})
            if not isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.dumps(fn.get("arguments") or {})
            calls.append(
                {
                    "id": tc.get("id") or "",
                    "type": tc.get("type") or "function",
                    "function": fn,
                }
            )
        if calls:
            row["tool_calls"] = calls
        elif "tool_calls" in row:
            del row["tool_calls"]
        cleaned.append(row)
    return cleaned


class _MimocodeModelShim:
    """mimoagent Model protocol adapter backed by the rollout OpenAI client (chat)."""

    def __init__(
        self,
        client: OpenAI,
        model: str,
        extra_body: dict[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> None:
        self.client = client
        self.config = _MimocodeModelConfig(
            model_name=model,
            model_kwargs={"extra_body": extra_body or {}},
            protocol="chat",
        )
        self.n_calls = 0
        self.token_stats = _TokenStats()
        self.temperature = temperature
        self.top_p = top_p

    def query(self, messages: list[dict], **kwargs) -> dict:
        call_kwargs: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": _openai_messages(messages),
        }
        for key in ("tools", "tool_choice"):
            if kwargs.get(key):
                call_kwargs[key] = kwargs[key]
        if self.temperature is not None:
            call_kwargs["temperature"] = self.temperature
        if self.top_p is not None:
            call_kwargs["top_p"] = self.top_p
        extra_body = self.config.model_kwargs.get("extra_body") or {}
        if extra_body:
            call_kwargs["extra_body"] = extra_body
        resp = self.client.chat.completions.create(**call_kwargs)  # type: ignore[arg-type]
        msg = resp.choices[0].message
        usage = getattr(resp, "usage", None)
        if usage is not None:
            self.token_stats.input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.token_stats.output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        self.n_calls += 1
        tool_calls = [
            {
                "id": tc.id or "",
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            }
            for tc in (msg.tool_calls or [])
            if getattr(tc, "type", "function") == "function"
        ]
        payload: dict[str, Any] = {
            "content": msg.content or "",
            "tool_calls": tool_calls,
        }
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning:
            payload["reasoning_content"] = reasoning
        return payload

    def get_template_vars(self) -> dict[str, Any]:
        stats = self.token_stats
        return asdict(self.config) | {
            "n_model_calls": self.n_calls,
            "input_tokens": stats.input_tokens,
            "output_tokens": stats.output_tokens,
            "cache_read_tokens": stats.cache_read_tokens,
            "cache_creation_tokens": stats.cache_creation_tokens,
            "total_tokens": stats.total_tokens,
        }


def _task_id(task: dict) -> str:
    extra = task.get("extra_info") or {}
    return str(extra.get("id") or extra.get("instance_id") or task.get("id") or "")


def _extract_workspace_rtl(workdir: pathlib.Path, last_message: str) -> str:
    for preferred in ("dut.v", "top.v", "dut.sv"):
        path = workdir / preferred
        if path.exists() and path.read_text().strip():
            return path.read_text().strip() + "\n"
    candidates = [
        p
        for ext in ("*.v", "*.sv")
        for p in workdir.glob(ext)
        if not p.name.startswith(("test_", "tb_", "tb.")) and p.stat().st_size > 0
    ]
    if candidates:
        newest = max(candidates, key=lambda p: p.stat().st_mtime)
        return newest.read_text().strip() + "\n"
    return extract_rtl(last_message or "")


def _instruction_for(task: dict, expose_tb: bool) -> str:
    prompt_text = task["prompt"][0]["content"]
    top = (task.get("extra_info") or {}).get("top") or ""
    tb = (task.get("reward_model") or {}).get("ground_truth") or ""
    text = (
        f"{prompt_text}\n\n"
        f"Work in the current workspace directory. Write your final synthesizable Verilog module "
        f"to `dut.v` (top module `{top}` if specified)."
    )
    if tb and expose_tb:
        text += (
            " A reference cocotb testbench is saved at `test_dut.py`; you may use bash to simulate "
            "`dut.v` with iverilog or verilator if available, then fix any bugs before finishing.\n"
        )
    else:
        text += (
            " The reference testbench is hidden and applied only at grading. You may write your own "
            "scratch tests and run iverilog/verilator via bash to verify syntax and logic before finishing.\n"
        )
    return text + "When done, reply with a short summary and the final module code block."


def _codex_model(
    client: OpenAI,
    model: str,
    extra_body: dict[str, Any] | None,
    temperature: float | None,
    top_p: float | None,
) -> Any:
    from mimoagent.models import get_model  # type: ignore[import-not-found]

    model_kwargs: dict[str, Any] = {
        "base_url": str(client.base_url),
        "api_key": getattr(client, "api_key", None) or "local",
    }
    if temperature is not None:
        model_kwargs["temperature"] = temperature
    if top_p is not None:
        model_kwargs["top_p"] = top_p
    if extra_body:
        model_kwargs["extra_body"] = extra_body
    return get_model(
        model,
        config={"model_name": model, "protocol": "responses", "model_kwargs": model_kwargs},
    )


def run_whitebox_episode(
    name: str,
    client: OpenAI,
    model: str,
    task: dict,
    max_turns: int = 6,
    extra_body: dict[str, Any] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> EpisodeTrace:
    """Run one in-process mimoagent white-box episode (`mimocode-agent`/`cc-agent`/`codex-agent`)."""
    if name not in HARNESS_MIX:
        raise HarnessNotConfigured(f"unsupported white-box harness: {name}")
    env_var = f"RTLCODINGAGENT_HARNESS_CMD_{name.upper().replace('-', '_')}"
    try:
        from mimoagent.environments.local import (  # type: ignore[import-not-found]
            LocalEnvironment,
        )
        if name == "mimocode-agent":
            from mimoagent.agents.mimocode.mimocode_agent import (  # type: ignore[import-not-found]
                MimocodeAgent as AgentCls,
            )
        elif name == "cc-agent":
            from mimoagent.agents.cc.cc_agent import (  # type: ignore[import-not-found]
                CCAgent as AgentCls,
            )
        else:
            from mimoagent.agents.codex.codex_agent import (  # type: ignore[import-not-found]
                CodexAgent as AgentCls,
            )
    except ImportError as exc:
        raise HarnessNotConfigured(
            f"{name} requires mimoagent ({MIMOCODE_REPO_HINT}); "
            f"alternatively set {env_var} to run an external CLI"
        ) from exc

    expose_tb = os.environ.get("EXPOSE_TESTBENCH", "0") == "1"
    instruction = _instruction_for(task, expose_tb)
    if name == "codex-agent":
        agent_model = _codex_model(client, model, extra_body, temperature, top_p)
    else:
        agent_model = _MimocodeModelShim(
            client, model, extra_body=extra_body, temperature=temperature, top_p=top_p
        )
    tb = (task.get("reward_model") or {}).get("ground_truth") or ""
    with tempfile.TemporaryDirectory(prefix="rtlcodingagent_mimo_") as tmp:
        workdir = pathlib.Path(tmp)
        (workdir / "SPEC.md").write_text(task["prompt"][0]["content"])
        if tb and expose_tb:
            (workdir / "test_dut.py").write_text(tb)
        env = LocalEnvironment(cwd=str(workdir), timeout=120)
        if name == "mimocode-agent":
            agent = AgentCls(
                agent_model,
                env,
                step_limit=max_turns,
                instance_template="{{task}}",
                tools=[{"tool": t} for t in MIMOCODE_TOOLS],
            )
        elif name == "cc-agent":
            agent = AgentCls(
                agent_model,
                env,
                step_limit=max_turns,
                instance_template="{{task}}",
                tools=[{"tool": t} for t in CC_TOOLS],
            )
        else:
            ptc = env_value("CODEX_AGENT_PTC", "0") == "1"
            agent = AgentCls(
                agent_model,
                env,
                step_limit=max_turns,
                instance_template="{{task}}",
                ptc=ptc,
            )
        _, last_message = agent.run(instruction)
        final_rtl = _extract_workspace_rtl(workdir, str(last_message or ""))
        history = [dict(m) for m in getattr(agent, "messages", []) if isinstance(m, dict)]

    trace = EpisodeTrace(
        task_id=_task_id(task),
        final_rtl=final_rtl,
        messages=history,
        harness=name,
    )
    trace.reward, trace.gate = compute_reward(final_rtl, task)
    return trace


def run_mimocode_agent_episode(
    client: OpenAI,
    model: str,
    task: dict,
    max_turns: int = 6,
    extra_body: dict[str, Any] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> EpisodeTrace:
    return run_whitebox_episode(
        "mimocode-agent",
        client,
        model,
        task,
        max_turns=max_turns,
        extra_body=extra_body,
        temperature=temperature,
        top_p=top_p,
    )


def run_cc_agent_episode(
    client: OpenAI,
    model: str,
    task: dict,
    max_turns: int = 6,
    extra_body: dict[str, Any] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> EpisodeTrace:
    return run_whitebox_episode(
        "cc-agent",
        client,
        model,
        task,
        max_turns=max_turns,
        extra_body=extra_body,
        temperature=temperature,
        top_p=top_p,
    )


def run_codex_agent_episode(
    client: OpenAI,
    model: str,
    task: dict,
    max_turns: int = 6,
    extra_body: dict[str, Any] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> EpisodeTrace:
    return run_whitebox_episode(
        "codex-agent",
        client,
        model,
        task,
        max_turns=max_turns,
        extra_body=extra_body,
        temperature=temperature,
        top_p=top_p,
    )


def run_black_box_episode(
    name: str,
    client: OpenAI,
    model: str,
    task: dict,
    max_turns: int = 6,
    out_dir: str = "",
) -> EpisodeTrace:
    """External CLI episode through the pinned command; still graded by RTL compute_reward."""
    del client, max_turns
    tid = _task_id(task)
    out = out_dir or f"artifacts/harness/{tid}-{name}"
    out_path = pathlib.Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    dataset_file = out_path / "task.jsonl"
    problem = task["prompt"][0]["content"]
    dataset_file.write_text(
        json.dumps(
            {"instance_id": tid, "problem_statement": problem, "user_message": problem},
            ensure_ascii=False,
        )
        + "\n"
    )
    command = resolve_command(name, tid, dataset_path=str(dataset_file), out_dir=out)
    env = dict(os.environ)
    env.setdefault("HARNESS_MODEL", model)
    subprocess.run(command, check=True, env=env)
    final_rtl = collect_result(out)
    trace = EpisodeTrace(task_id=tid, final_rtl=final_rtl, harness=name)
    trace.reward, trace.gate = compute_reward(final_rtl, task)
    return trace


def run_episode(
    client: OpenAI,
    model: str,
    task: dict,
    max_turns: int = 6,
    extra_body: dict[str, Any] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> EpisodeTrace:
    """Rollout entry point: dispatches to the group-bound row harness."""
    name = resolve_task_harness(task)
    override = os.environ.get(
        f"RTLCODINGAGENT_HARNESS_CMD_{name.upper().replace('-', '_')}", ""
    )
    if override:
        return run_black_box_episode(name, client, model, task, max_turns)
    if extra_body is None:
        extra_body_raw = os.environ.get("MIMOCODE_EXTRA_BODY", "")
        extra_body = json.loads(extra_body_raw) if extra_body_raw else None
    if temperature is None and os.environ.get("MIMOCODE_TEMPERATURE"):
        temperature = float(os.environ["MIMOCODE_TEMPERATURE"])
    if top_p is None and os.environ.get("MIMOCODE_TOP_P"):
        top_p = float(os.environ["MIMOCODE_TOP_P"])
    if name == "mimocode-agent":
        return run_mimocode_agent_episode(
            client,
            model,
            task,
            max_turns=max_turns,
            extra_body=extra_body,
            temperature=temperature,
            top_p=top_p,
        )
    if name == "cc-agent":
        return run_cc_agent_episode(
            client,
            model,
            task,
            max_turns=max_turns,
            extra_body=extra_body,
            temperature=temperature,
            top_p=top_p,
        )
    return run_codex_agent_episode(
        client,
        model,
        task,
        max_turns=max_turns,
        extra_body=extra_body,
        temperature=temperature,
        top_p=top_p,
    )
