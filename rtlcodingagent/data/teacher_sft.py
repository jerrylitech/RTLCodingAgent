"""Cloud teacher SFT for hard RTL tasks on Alibaba Cloud Bailian (Qwen4 etc.).

Only hard train tasks from Pass@8 difficulty grading (route == "sft")
are sent to cloud teachers. Teachers run in order (default `qwen4-max`, then
`qwen3.7-plus` via HARD_TEACHER_MODELS); a trajectory is kept only when its final
RTL passes both Icarus and Verilator on the task testbench. A hard task that no
teacher solves is dropped from SFT. Assistant reasoning is stored in
`reasoning_content` so Qwen3.5 chat templates render `<think>...</think>`.

Requires DASHSCOPE_API_KEY for real runs (shell env or repo-root `.env`, which
is read directly outside `make`). `--dry-run` prints the offline plan without
an API key or network calls. Never print or write the API key.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
from collections.abc import Callable
from typing import Any

from openai import OpenAI

from rtlcodingagent.data.task_difficulty import difficulty_route
from rtlcodingagent.data.task_split import SEED, assign_split
from rtlcodingagent.env_utils import env_value
from rtlcodingagent.harness.agent_loop import run_episode

DASHSCOPE_COMPATIBLE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_TEACHERS = ("qwen4-max", "qwen3.7-plus")
DEFAULT_INPUT = pathlib.Path("artifacts/verified.jsonl")
DEFAULT_GRADES = pathlib.Path("artifacts/difficulty/task_grades.json")
OUT_DIR = pathlib.Path("artifacts/sft/teacher_hard")


def teacher_models() -> list[str]:
    raw = env_value("HARD_TEACHER_MODELS")
    if raw.strip():
        return [m.strip() for m in raw.split(",") if m.strip()]
    return list(DEFAULT_TEACHERS)


def cloud_base_url() -> str:
    url = env_value("DASHSCOPE_COMPATIBLE_BASE_URL") or DASHSCOPE_COMPATIBLE_BASE_URL
    return url.rstrip("/")


def cloud_teacher_client(api_key: str | None = None, base_url: str | None = None) -> OpenAI:
    key = api_key if api_key is not None else env_value("DASHSCOPE_API_KEY")
    if not key:
        raise RuntimeError(
            "DASHSCOPE_API_KEY is not set; export your Alibaba Cloud Bailian API key "
            "in the shell or .env (never commit it)"
        )
    return OpenAI(base_url=base_url or cloud_base_url(), api_key=key, timeout=600.0)


def teacher_thinking_body(model: str) -> dict[str, Any]:
    """DashScope compatible-mode enables deep thinking via top-level enable_thinking."""
    extra_raw = env_value("TEACHER_EXTRA_BODY")
    base: dict[str, Any] = {}
    m = model.lower()
    if "qwen" in m:
        base["enable_thinking"] = True
    if extra_raw.strip():
        base.update(json.loads(extra_raw))
    return base


def select_hard_records(
    records: list[dict[str, Any]],
    grades: dict[str, dict[str, Any]],
    split: str = "train",
) -> list[dict[str, Any]]:
    """Train-split hard tasks routed to sft (val/test never enter SFT)."""
    hard = []
    for rec in records:
        rid = rec.get("id", "")
        if assign_split(rec, SEED) != split:
            continue
        grade = grades.get(rid) or {}
        # Student Pass@k grades only; teacher rollout or record-level labels do not count.
        diff = grade.get("difficulty")
        route = grade.get("route") or difficulty_route(str(diff))
        if diff == "hard" and route == "sft":
            hard.append(rec)
    return hard


def sft_messages_from_trace(trace: Any, rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a passing episode into SFT messages keeping reasoning_content separate."""
    spec = rec.get("spec") or (rec.get("prompt") or [{"content": ""}])[0].get("content", "")
    raw_messages = list(getattr(trace, "messages", None) or [])
    out: list[dict[str, Any]] = []
    if raw_messages:
        for m in raw_messages:
            role = m.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                continue
            row: dict[str, Any] = {"role": role, "content": m.get("content") or ""}
            if m.get("tool_calls"):
                row["tool_calls"] = m["tool_calls"]
            if m.get("tool_call_id"):
                row["tool_call_id"] = m["tool_call_id"]
            if role == "assistant" and m.get("reasoning_content"):
                row["reasoning_content"] = m["reasoning_content"]
            out.append(row)
    if not out:
        out = [
            {"role": "user", "content": spec},
            {
                "role": "assistant",
                "content": trace.final_rtl,
                "reasoning_content": trace.final_reasoning or "",
            },
        ]
    for i in range(len(out) - 1, -1, -1):
        if out[i]["role"] == "assistant":
            out[i]["content"] = trace.final_rtl
            if trace.final_reasoning and not out[i].get("reasoning_content"):
                out[i]["reasoning_content"] = trace.final_reasoning
            break
    return out


def _verified_by_sandbox(sb: Any, rtl: str, tb: str) -> bool:
    if not rtl or not tb:
        return False
    sources = {"dut.v": rtl, "test_dut.py": tb}
    a = sb.sim(sources, top=_top_of(rtl, tb), simulator="icarus")
    b = sb.sim(sources, top=_top_of(rtl, tb), simulator="verilator")
    return bool(a.passed and b.passed)


def _top_of(rtl: str, tb: str) -> str:
    from rtlcodingagent.data.normalize import module_name

    return module_name(rtl)


def generate_teacher_sft(
    hard_records: list[dict[str, Any]],
    teachers: list[str],
    client: OpenAI,
    samples_per_task: int = 1,
    attempts_per_teacher: int = 2,
    max_turns: int = 8,
    verify_fn: Callable[[str, dict], bool] | None = None,
    run_fn: Callable[..., Any] | None = None,
    sandbox: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect verified trajectories from ordered cloud teachers; drop unsolved hard tasks."""
    run_fn = run_fn or run_episode
    rows: list[dict[str, Any]] = []
    teacher_counts: dict[str, int] = {t: 0 for t in teachers}
    solved = 0
    dropped_ids: list[str] = []
    attempts_total = 0

    for rec in hard_records:
        task: dict[str, Any] = {
            "prompt": rec.get("prompt") or [{"role": "user", "content": rec["spec"]}],
            "reward_model": rec.get("reward_model") or {"ground_truth": rec.get("tb", "")},
            "extra_info": {
                **(rec.get("extra_info") or {}),
                "id": rec["id"],
                "top": rec.get("module") or (rec.get("extra_info") or {}).get("top"),
            },
        }
        kept_for_task = 0
        for teacher in teachers:
            if kept_for_task >= samples_per_task:
                break
            extra_body = teacher_thinking_body(teacher)
            for _ in range(max(1, attempts_per_teacher)):
                if kept_for_task >= samples_per_task:
                    break
                attempts_total += 1
                trace = run_fn(client, teacher, task, max_turns=max_turns, extra_body=extra_body)
                rtl = trace.final_rtl or ""
                tb = str((task.get("reward_model") or {}).get("ground_truth") or "")
                passed = (
                    bool(verify_fn(rtl, rec))
                    if verify_fn is not None
                    else _verified_by_sandbox(sandbox, rtl, tb)
                )
                if not passed:
                    continue
                rows.append(
                    {
                        "messages": sft_messages_from_trace(trace, rec),
                        "is_filtered": True,
                        "task_id": rec["id"],
                        "teacher_model": teacher,
                    }
                )
                teacher_counts[teacher] = teacher_counts.get(teacher, 0) + 1
                kept_for_task += 1
        if kept_for_task > 0:
            solved += 1
        else:
            dropped_ids.append(rec["id"])

    stats = {
        "teachers": list(teachers),
        "hard_tasks": len(hard_records),
        "solved_tasks": solved,
        "dropped_tasks": len(dropped_ids),
        "dropped_task_ids": dropped_ids,
        "kept_trajectories": len(rows),
        "attempts": attempts_total,
        "samples_per_task": samples_per_task,
        "teacher_counts": teacher_counts,
    }
    return rows, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cloud teacher SFT for hard RTL tasks (Qwen4 etc.)")
    parser.add_argument("--dry-run", action="store_true", help="Offline plan; no key or network needed")
    parser.add_argument("--input", type=pathlib.Path, default=DEFAULT_INPUT)
    parser.add_argument("--grades", type=pathlib.Path, default=DEFAULT_GRADES)
    parser.add_argument("--samples-per-task", type=int, default=int(os.environ.get("HARD_TEACHER_PER_TASK", "1")))
    parser.add_argument("--attempts-per-teacher", type=int, default=int(os.environ.get("HARD_TEACHER_ATTEMPTS", "2")))
    args = parser.parse_args(argv)

    teachers = teacher_models()
    grades = json.loads(args.grades.read_text(encoding="utf-8")) if args.grades.exists() else {}
    if not grades:
        from rtlcodingagent.data.build_rl_task_pool import load_difficulty_map

        grades = load_difficulty_map()
    recs = [json.loads(line) for line in args.input.open(encoding="utf-8") if line.strip()]
    hard = select_hard_records(recs, grades)

    if args.dry_run:
        plan = {
            "endpoint": cloud_base_url(),
            "teachers": teachers,
            "hard_train_tasks": len(hard),
            "samples_per_task": args.samples_per_task,
            "out_dir": str(OUT_DIR),
            "api_key_env": "DASHSCOPE_API_KEY",
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    client = cloud_teacher_client()
    from rtlcodingagent.sandbox.client import Sandbox

    sb = Sandbox()
    rows, stats = generate_teacher_sft(
        hard,
        teachers,
        client,
        samples_per_task=args.samples_per_task,
        attempts_per_teacher=args.attempts_per_teacher,
        sandbox=sb,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "train.jsonl"
    with out_file.open("w", encoding="utf-8") as fo:
        for row in rows:
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "dropped_task_ids"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
