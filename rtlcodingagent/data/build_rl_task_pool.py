"""RL pool: tasks with TB, port metadata and PPA constraints, in verl and ms-swift views.

Rows follow the MiMo-V2.6-RL-oss contract (`data_source`, `ability`, `agent_name`,
`prompt`, `reward_model`, `extra_info`) so they drop into the same verl
Parquet path the MiMo team trains on. `agent_name` rotates across the mixed
white-box harnesses (`mimocode-agent`, `codex-agent`, `cc-agent`); because verl
repeats each prompt row `n` times for its GRPO group, all rollouts in one group
share a single harness (group-bound harness mixing, MiMo-V2.6 paper section 6.2).
Only medium tasks (student Pass@8 pass rate 0.25-0.75, or Pass@2 1/2 in local
tests) enter the RL pool by default (`RL_MEDIUM_ONLY=1`); easy tasks are
discarded and hard tasks go to cloud teacher SFT. Difficulty labels come ONLY
from student grades (`artifacts/difficulty/task_grades.json`); teacher rollout
stats (`trajectory_stats.json`) are never student difficulty. Unrated tasks are
excluded from the medium pool until student grading runs.
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from rtlcodingagent.data import funnel_counters
from rtlcodingagent.data.task_difficulty import (
    classify_module_scope,
    difficulty_route,
)
from rtlcodingagent.data.task_split import (
    SPLIT_NAMES,
    TEST_FRACTION,
    VAL_FRACTION,
    assign_split,
    split_records,
)
from rtlcodingagent.harness.harness_registry import HARNESS_MIX, assign_harnesses

IN = pathlib.Path("artifacts/verified.jsonl")
OUT = pathlib.Path("artifacts/rl")
N = int(os.environ.get("RL_POOL_SIZE", "2000"))
SEED = 42
DOCKER_IMAGE = os.environ.get("RL_DOCKER_IMAGE", "rtlcodingagent/sim:0.1")
DATASET_TYPE = "rtlcodingagent-rtl"
GRADE_FILES = (pathlib.Path("artifacts/difficulty/task_grades.json"),)
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
PARQUET_SCHEMA = pa.schema(
    [
        ("data_source", pa.string()),
        ("ability", pa.string()),
        ("agent_name", pa.string()),
        ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
        (
            "reward_model",
            pa.struct([("ground_truth", pa.string()), ("style", pa.string())]),
        ),
        (
            "extra_info",
            pa.struct(
                [
                    ("dataset_type", pa.string()),
                    ("index", pa.int64()),
                    ("instance_id", pa.string()),
                    ("instance_json", pa.string()),
                ]
            ),
        ),
    ]
)
DEFAULT_PPA = {
    "clock_ns": 10.0,
    "liberty": "nangate45",
    "activity": None,
    "area_um2": 1000.0,
    "power_mw": 10.0,
}


def resolve_task_difficulty(rec: dict, difficulty_by_id: dict | None = None) -> str:
    """Student difficulty only: explicit student grades map, else student_difficulty, else unrated."""
    stats = (difficulty_by_id or {}).get(rec["id"]) or {}
    if stats.get("difficulty") in VALID_DIFFICULTIES:
        return str(stats["difficulty"])
    student_label = rec.get("student_difficulty")
    if student_label in VALID_DIFFICULTIES:
        return str(student_label)
    return "unrated"


def load_difficulty_map() -> dict:
    for path in GRADE_FILES:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    return {}


def filter_medium_tasks(
    recs: list[dict], difficulty_by_id: dict | None = None, medium_only: bool = True
) -> list[dict]:
    if not medium_only:
        return list(recs)
    return [
        rec for rec in recs if resolve_task_difficulty(rec, difficulty_by_id) == "medium"
    ]


def build_rows(
    pool: list[dict],
    mix: tuple[str, ...] = HARNESS_MIX,
    difficulty_by_id: dict | None = None,
) -> list[dict]:
    """One RL-oss-contract row per task, rotating `agent_name` across the harness mix."""
    harnesses = assign_harnesses(len(pool), mix)
    rows = []
    for index, (rec, agent_name) in enumerate(zip(pool, harnesses)):
        ppa = rec.get("ppa") or DEFAULT_PPA
        module_scope = rec.get("module_scope") or classify_module_scope(rec.get("rtl", ""))
        difficulty = resolve_task_difficulty(rec, difficulty_by_id)
        instance_json = json.dumps(
            {
                "cwd": "/workspace",
                "dataset_type": DATASET_TYPE,
                "docker_image": DOCKER_IMAGE,
                "instance_id": rec["id"],
                "problem_statement": rec["spec"],
                "top": rec.get("module") or rec.get("top") or "",
                "port_meta": rec["port_meta"],
                "ppa": ppa,
                "module_scope": module_scope,
                "difficulty": difficulty,
                "route": difficulty_route(difficulty),
                "split": assign_split(rec),
            },
            ensure_ascii=False,
        )
        rows.append(
            {
                "data_source": rec["source"],
                "ability": "rtl",
                "agent_name": agent_name,
                "prompt": [{"role": "user", "content": rec["spec"]}],
                "reward_model": {"ground_truth": rec["tb"], "style": "rule"},
                "extra_info": {
                    "dataset_type": DATASET_TYPE,
                    "index": index,
                    "instance_id": rec["id"],
                    "instance_json": instance_json,
                },
            }
        )
    return rows


def select_pool(recs: list[dict], n: int, seed: int = SEED) -> dict[str, list[dict]]:
    """Take up to n tasks while preserving the shared train/val/test assignment."""
    n = min(n, len(recs))
    by_split = split_records(recs, seed)
    rng = random.Random(seed)
    for group in by_split.values():
        rng.shuffle(group)
    if n <= 0:
        return {name: [] for name in SPLIT_NAMES}
    if n >= len(recs):
        return by_split
    n_val = min(len(by_split["val"]), max(1, round(n * VAL_FRACTION)))
    n_test = min(len(by_split["test"]), max(1, round(n * TEST_FRACTION)))
    n_train = min(len(by_split["train"]), max(0, n - n_val - n_test))
    return {
        "train": by_split["train"][:n_train],
        "val": by_split["val"][:n_val],
        "test": by_split["test"][:n_test],
    }


def main() -> None:
    recs = [rec for rec in (json.loads(line) for line in IN.open()) if rec.get("align_ok", True)]
    diff_map = load_difficulty_map()
    medium_only = os.environ.get("RL_MEDIUM_ONLY", "1") != "0"
    pool = filter_medium_tasks(recs, diff_map, medium_only=medium_only)
    if medium_only and not pool:
        print(
            "RL medium pool is empty: no student medium grades found in "
            "artifacts/difficulty/task_grades.json (teacher Pass@2 stats do not count). "
            "Serve the student endpoint and run 'make grade-difficulty' "
            "(or 'make grade-difficulty-local' for Pass@2), then rebuild.",
            file=sys.stderr,
        )
    selected = select_pool(pool, N, SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in SPLIT_NAMES:
        rows = build_rows(selected[name], difficulty_by_id=diff_map)
        total += len(rows)
        pq.write_table(pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA), OUT / f"{name}.parquet")
        with (OUT / f"{name}.swift.jsonl").open("w") as fo:
            for row in rows:
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    funnel_counters.record("rl_pool", total)


if __name__ == "__main__":
    main()
