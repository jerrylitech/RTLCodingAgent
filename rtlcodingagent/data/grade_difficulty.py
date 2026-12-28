"""Empirical difficulty grading by student Pass@k (samples from DIFFICULTY_SAMPLES).

Code default Pass@8: each task is sampled 8 times (temperature=0.8, top_p=0.8) from the
student model. A sample passes only when its RTL passes the cocotb testbench on
both Icarus and Verilator (the episode's `sim_pass`/`ppa` reward gate, or an
explicit verify_fn). Pass rate in [0.25, 0.75] is medium -> RL; rate < 0.25
is hard -> sft; rate > 0.75 is easy -> discarded. Repo `.env` sets
`DIFFICULTY_SAMPLES=3` for local Pass@3 (0/3 hard, 1-2/3 medium, 3/3 easy).

Pass@2 smoke (`--local-test` or DIFFICULTY_LOCAL_TEST=1): 2/2 easy,
1/2 medium, 0/2 hard, using the same pass-rate band formula.

`data/examples/example/task.json` is a standalone example task (`role: "example"`)
that demonstrates one full record and can be graded alone with `--example`; it
is excluded from the train/val/test task pool.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from rtlcodingagent.data.task_difficulty import (
    LOCAL_TEST_SAMPLES,
    PASS8_SAMPLES,
    PASS8_TEMPERATURE,
    PASS8_TOP_P,
    classify_local_test_difficulty,
    classify_sample_difficulty,
    difficulty_route,
)
from rtlcodingagent.env_utils import env_value

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXAMPLE_TASK_PATH = REPO_ROOT / "data" / "examples" / "example" / "task.json"
DEFAULT_INPUT = pathlib.Path("artifacts/verified.jsonl")
DEFAULT_OUTPUT = pathlib.Path("artifacts/difficulty/task_grades.json")
SUMMARY_OUTPUT = pathlib.Path("artifacts/difficulty/summary.json")

DEFAULT_STUDENT_MODEL = "Qwen/Qwen3.5-9B"


@dataclass(frozen=True)
class SamplingPlan:
    samples: int = PASS8_SAMPLES
    temperature: float = PASS8_TEMPERATURE
    top_p: float = PASS8_TOP_P

    @classmethod
    def local_test(cls) -> SamplingPlan:
        return cls(samples=LOCAL_TEST_SAMPLES)

    @property
    def scheme(self) -> str:
        return f"pass@{self.samples}"


def load_example_task(path: pathlib.Path | None = None) -> dict[str, Any]:
    return json.loads((path or EXAMPLE_TASK_PATH).read_text(encoding="utf-8"))


def episode_task(rec: dict[str, Any]) -> dict[str, Any]:
    extra = dict(rec.get("extra_info") or {})
    task_id = str(rec.get("id") or extra.get("id") or extra.get("instance_id") or "")
    extra["id"] = task_id
    extra.setdefault("instance_id", task_id)
    top = rec.get("module") or extra.get("top") or ""
    extra.setdefault("top", top)
    extra.setdefault("ppa", rec.get("ppa") or {"clock_ns": 10.0, "liberty": "nangate45"})
    gt = (rec.get("reward_model") or {}).get("ground_truth") or rec.get("tb") or ""
    prompt = rec.get("prompt")
    if not isinstance(prompt, list):
        prompt = [{"role": "user", "content": rec.get("spec", "")}]
    return {
        "prompt": prompt,
        "reward_model": {"ground_truth": gt},
        "extra_info": extra,
    }


def is_sample_pass(trace: Any, rec: dict[str, Any], verify_fn: Callable[[str, dict], bool] | None) -> bool:
    rtl = getattr(trace, "final_rtl", "") or ""
    if not rtl:
        return False
    if verify_fn is not None:
        return bool(verify_fn(rtl, rec))
    return getattr(trace, "gate", "") in {"sim_pass", "ppa"}


def grade_task(
    client: OpenAI,
    model: str,
    rec: dict[str, Any],
    plan: SamplingPlan | None = None,
    extra_body: dict[str, Any] | None = None,
    run_fn: Callable[..., Any] | None = None,
    verify_fn: Callable[[str, dict], bool] | None = None,
    max_turns: int = 4,
    served_weights: str = "",
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Sample `plan.samples` episodes and classify by Pass@k pass-rate bands."""
    plan = plan or SamplingPlan()
    runner: Callable[..., Any]
    if run_fn is None:
        from rtlcodingagent.harness.agent_loop import run_episode

        runner = run_episode
    else:
        runner = run_fn
    task = episode_task(rec)
    passes = 0
    errors = 0
    for _ in range(plan.samples):
        try:
            if run_fn is None:
                trace = runner(
                    client,
                    served_weights or model,
                    task,
                    max_turns=max_turns,
                    extra_body={"max_tokens": max_tokens, **(extra_body or {})},
                    temperature=plan.temperature,
                    top_p=plan.top_p,
                    early_stop_on_sim=True,
                )
            else:
                trace = runner(
                    client,
                    served_weights or model,
                    task,
                    max_turns=max_turns,
                    extra_body=extra_body,
                    temperature=plan.temperature,
                    top_p=plan.top_p,
                )
        except Exception as exc:  # noqa: BLE001 - one failed rollout counts as non-pass
            errors += 1
            print(f"sample error on {rec.get('id')}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if is_sample_pass(trace, rec, verify_fn):
            passes += 1
    difficulty = (
        classify_local_test_difficulty(passes, plan.samples)
        if plan.samples == LOCAL_TEST_SAMPLES
        else classify_sample_difficulty(passes, plan.samples)
    )
    return {
        "samples": plan.samples,
        "passes": passes,
        "pass_rate": passes / plan.samples if plan.samples else 0.0,
        "difficulty": difficulty,
        "route": difficulty_route(difficulty),
        "temperature": plan.temperature,
        "top_p": plan.top_p,
        "scheme": plan.scheme,
        "model": model,
        "served_weights": served_weights or model,
        "errors": errors,
    }


def plan_from_env(local_test: bool = False) -> SamplingPlan:
    if local_test or env_value("DIFFICULTY_LOCAL_TEST") == "1":
        return SamplingPlan.local_test()
    samples = int(env_value("DIFFICULTY_SAMPLES", str(PASS8_SAMPLES)))
    temperature = float(env_value("DIFFICULTY_TEMPERATURE", str(PASS8_TEMPERATURE)))
    top_p = float(env_value("DIFFICULTY_TOP_P", str(PASS8_TOP_P)))
    return SamplingPlan(samples=samples, temperature=temperature, top_p=top_p)


def summarize(grades: dict[str, dict]) -> dict[str, Any]:
    train_like = {k: v for k, v in grades.items() if v.get("role") != "example"}
    counts = {"easy": 0, "medium": 0, "hard": 0}
    for g in train_like.values():
        d = g.get("difficulty")
        if d in counts:
            counts[d] += 1
    meta = next(iter(train_like.values()), {})
    return {
        "scheme": meta.get("scheme", "pass@8"),
        "samples": meta.get("samples", PASS8_SAMPLES),
        "temperature": meta.get("temperature", PASS8_TEMPERATURE),
        "top_p": meta.get("top_p", PASS8_TOP_P),
        "tasks": len(train_like),
        "model": meta.get("model", ""),
        "errors": sum(int(g.get("errors", 0)) for g in train_like.values()),
        "counts": counts,
        "routes": {
            "discard": counts["easy"],
            "rl": counts["medium"],
            "sft": counts["hard"],
        },
    }


def _atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def student_client() -> OpenAI:
    base_url = (
        env_value("STUDENT_BASE_URL")
        or env_value("VLLM_BASE_URL")
        or env_value("SMOKE_MODEL_BASE_URL")
        or "http://localhost:8000/v1"
    )
    api_key = env_value("STUDENT_API_KEY", "local")
    return OpenAI(base_url=base_url, api_key=api_key)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grade task difficulty with student Pass@k (DIFFICULTY_SAMPLES / --local-test)")
    parser.add_argument("--local-test", action="store_true", help="Pass@2 local test profile")
    parser.add_argument("--example", action="store_true", help="Grade only the example task")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without calling the model")
    parser.add_argument("--input", type=pathlib.Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent tasks to grade")
    parser.add_argument("--max-turns", type=int, default=4, help="Max tool turns per sample")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max generated tokens per turn")
    parser.add_argument("--served-weights", default="", help="Actual served weights repo id for provenance")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing graded task IDs from --output")
    args = parser.parse_args(argv)

    plan = plan_from_env(local_test=args.local_test)
    model = env_value("STUDENT_MODEL", DEFAULT_STUDENT_MODEL)
    if args.example:
        example = load_example_task()
        if args.dry_run:
            print(json.dumps({"example": example["id"], "model": model, "plan": plan.__dict__}))
            return
        grade = grade_task(student_client(), model, example, plan=plan, served_weights=args.served_weights)
        out = REPO_ROOT / "artifacts" / "difficulty" / "example_grade.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(grade, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(grade, ensure_ascii=False))
        return

    recs = [json.loads(line) for line in args.input.open(encoding="utf-8") if line.strip()]
    if args.limit:
        recs = recs[: args.limit]
    if args.dry_run:
        print(json.dumps({"tasks": len(recs), "model": model, "plan": plan.__dict__}))
        return

    client = student_client()
    client.timeout = 600.0
    client.max_retries = 2
    collected: dict[str, dict[str, Any]] = {}
    if args.skip_existing and args.output.exists():
        prior = json.loads(args.output.read_text(encoding="utf-8"))
        wanted = {str(rec["id"]) for rec in recs}
        for key, val in prior.items():
            if (
                str(key) in wanted
                and isinstance(val, dict)
                and val.get("difficulty") in {"easy", "medium", "hard"}
                and not val.get("errors")
            ):
                item = dict(val)
                item["route"] = difficulty_route(str(item["difficulty"]))
                collected[str(key)] = item
    pending = [rec for rec in recs if str(rec["id"]) not in collected]
    if collected:
        ordered_prior = {str(rec["id"]): collected[str(rec["id"])] for rec in recs if str(rec["id"]) in collected}
        _atomic_write_json(args.output, ordered_prior)
        print(f"skip-existing reused {len(collected)} graded tasks; {len(pending)} remaining", file=sys.stderr, flush=True)

    def _checkpoint() -> None:
        ordered = {str(rec["id"]): collected[str(rec["id"])] for rec in recs if str(rec["id"]) in collected}
        _atomic_write_json(args.output, ordered)
        summary = summarize(ordered)
        summary["quantization"] = env_value("STUDENT_QUANTIZATION", "")
        summary["served_weights"] = args.served_weights
        summary["endpoint"] = str(client.base_url)
        summary["completed_tasks"] = len(ordered)
        _atomic_write_json(SUMMARY_OUTPUT, summary)

    def _report(done: int, rec: dict, g: dict) -> None:
        print(
            f"difficulty {done}/{len(recs)} {rec['id']} pass={g['passes']}/{g['samples']} "
            f"errors={g['errors']} rate={g['pass_rate']:.3f} -> {g['difficulty']} ({g['route']})",
            file=sys.stderr,
            flush=True,
        )

    if args.workers > 1 and pending:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    grade_task,
                    client,
                    model,
                    rec,
                    plan=plan,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    served_weights=args.served_weights,
                ): rec
                for rec in pending
            }
            for fut in as_completed(futures):
                rec = futures[fut]
                g = fut.result()
                collected[str(rec["id"])] = g
                _report(len(collected), rec, g)
                _checkpoint()
    else:
        for rec in pending:
            g = grade_task(
                client,
                model,
                rec,
                plan=plan,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                served_weights=args.served_weights,
            )
            collected[str(rec["id"])] = g
            _report(len(collected), rec, g)
            _checkpoint()

    for retry_round in range(2):
        errored = [rec for rec in recs if collected.get(str(rec["id"]), {}).get("errors", 0) > 0]
        if not errored:
            break
        print(
            f"retrying {len(errored)} tasks with sample errors (round {retry_round + 1})",
            file=sys.stderr,
            flush=True,
        )
        for rec in errored:
            g = grade_task(
                client,
                model,
                rec,
                plan=plan,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                served_weights=args.served_weights,
            )
            key = str(rec["id"])
            if g["errors"] <= collected[key]["errors"]:
                collected[key] = g
            _checkpoint()

    ordered = {str(rec["id"]): collected[str(rec["id"])] for rec in recs if str(rec["id"]) in collected}
    summary = summarize(ordered)
    summary["quantization"] = env_value("STUDENT_QUANTIZATION", "")
    summary["served_weights"] = args.served_weights
    summary["endpoint"] = str(client.base_url)
    summary["completed_tasks"] = len(ordered)
    _atomic_write_json(SUMMARY_OUTPUT, summary)
    print(json.dumps(summary, ensure_ascii=False))
    if summary["errors"]:
        raise SystemExit(
            f"grading incomplete: {summary['errors']} sample(s) errored after retries; "
            "refusing to report clean Pass@k grades"
        )


if __name__ == "__main__":
    main()
