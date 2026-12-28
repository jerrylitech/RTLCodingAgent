import json

from rtlcodingagent.data.build_rl_task_pool import (
    DATASET_TYPE,
    DOCKER_IMAGE,
    build_rows,
    select_pool,
)
from rtlcodingagent.data.task_split import split_records

REC = {
    "id": "task-0",
    "source": "demo",
    "spec": "a counter with enable",
    "tb": "cocotb testbench text",
    "port_meta": {"clk": {"direction": "input", "width": 1}},
}


def _recs(n: int) -> list[dict]:
    return [{**REC, "id": f"task-{i}"} for i in range(n)]


def test_rows_follow_rl_oss_contract():
    rows = build_rows(_recs(2), mix=("mimocode-agent",))
    row = rows[0]
    assert set(row) == {
        "data_source",
        "ability",
        "agent_name",
        "prompt",
        "reward_model",
        "extra_info",
    }
    assert row["ability"] == "rtl"
    assert row["prompt"] == [{"role": "user", "content": REC["spec"]}]
    assert row["reward_model"] == {"ground_truth": REC["tb"], "style": "rule"}
    assert row["agent_name"] == "mimocode-agent"
    extra = row["extra_info"]
    assert extra["dataset_type"] == DATASET_TYPE
    assert extra["instance_id"] == "task-0"
    assert extra["index"] == 0
    instance = json.loads(extra["instance_json"])
    assert instance["docker_image"] == DOCKER_IMAGE
    assert instance["instance_id"] == "task-0"
    assert instance["problem_statement"] == REC["spec"]
    assert instance["port_meta"] == REC["port_meta"]
    assert instance["ppa"]["liberty"] == "nangate45"
    assert instance["module_scope"] == "single-module"
    assert instance["difficulty"] == "unrated"
    assert instance["split"] in {"train", "val", "test"}


def test_harness_mix_rotates_group_bound():
    rows = build_rows(_recs(9))
    labels = [row["agent_name"] for row in rows]
    assert labels[:3] == labels[3:6] == labels[6:9]
    assert labels[:3] == ["mimocode-agent", "codex-agent", "cc-agent"]


def test_select_pool_keeps_all_splits_when_capacity_exceeds_pool():
    recs = _recs(16)
    selected = select_pool(recs, 4096)
    expected = split_records(recs)
    assert {
        name: sorted(rec["id"] for rec in group) for name, group in selected.items()
    } == {
        name: sorted(rec["id"] for rec in group) for name, group in expected.items()
    }



def test_medium_only_filter_and_difficulty_annotation():
    from rtlcodingagent.data.build_rl_task_pool import filter_medium_tasks

    recs = _recs(4)
    grades = {
        "task-0": {"difficulty": "easy"},
        "task-1": {"difficulty": "medium"},
        "task-2": {"difficulty": "hard"},
        "task-3": {"difficulty": "medium"},
    }
    medium = filter_medium_tasks(recs, grades, medium_only=True)
    assert [r["id"] for r in medium] == ["task-1", "task-3"]
    rows = build_rows(medium, difficulty_by_id=grades)
    assert {r["agent_name"] for r in rows} <= {"mimocode-agent", "codex-agent", "cc-agent"}
    for row in rows:
        inst = json.loads(row["extra_info"]["instance_json"])
        assert inst["difficulty"] == "medium"
        assert inst["route"] == "rl"


def test_teacher_difficulty_never_counts_as_student(monkeypatch, tmp_path):
    from rtlcodingagent.data import build_rl_task_pool as pool_mod

    rec = {**REC, "difficulty": "medium", "eval_pass_rate": 0.5}
    assert pool_mod.resolve_task_difficulty(rec) == "unrated"
    assert pool_mod.filter_medium_tasks([rec], medium_only=True) == []
    grades = {rec["id"]: {"difficulty": "medium", "route": "rl"}}
    assert pool_mod.filter_medium_tasks([rec], difficulty_by_id=grades) == [rec]
    assert pool_mod.GRADE_FILES == (pool_mod.GRADE_FILES[0],)
    assert pool_mod.GRADE_FILES[0].name == "task_grades.json"

    # Empty medium pool still writes a valid 6-column parquet with the RL-oss schema.
    import pyarrow.parquet as pq

    monkeypatch.setattr(pool_mod, "IN", _write_jsonl(tmp_path / "in.jsonl", [rec]))
    monkeypatch.setattr(pool_mod, "OUT", tmp_path / "out")
    monkeypatch.setattr(pool_mod, "GRADE_FILES", (tmp_path / "missing_grades.json",))
    monkeypatch.setenv("RL_MEDIUM_ONLY", "1")
    pool_mod.main()
    table = pq.read_table(tmp_path / "out" / "train.parquet")
    assert table.num_rows == 0
    assert len(table.column_names) == 6


def _write_jsonl(path, rows):
    import json as _json

    path.write_text("".join(_json.dumps(r) + "\n" for r in rows))
    return path
