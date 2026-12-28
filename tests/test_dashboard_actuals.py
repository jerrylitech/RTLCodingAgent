from __future__ import annotations

import json
from pathlib import Path

import pytest

from rtlcodingagent.harness.dashboard_actuals import (
    build_actual_dashboard_telemetry,
    build_actual_data_snapshot,
    build_actual_training_snapshot,
)


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def test_actual_data_snapshot_reads_local_pipeline_artifacts():
    snapshot = build_actual_data_snapshot()
    if not snapshot["available"]:
        pytest.skip("local data artifacts not generated")
    art = Path("artifacts")
    verified = _line_count(art / "verified.jsonl")
    sft_split_counts = [_line_count(art / "sft" / f"{s}.jsonl") for s in ("train", "val", "test")]
    sft_train_set = _line_count(art / "sft" / "train_set.jsonl")
    assert verified > 16
    values = {item["label_en"]: item["value"] for item in snapshot["kpis"]}
    assert values["Local verified corpus"] == str(verified)
    assert values["Local splits"] == " / ".join(str(c) for c in sft_split_counts)
    assert values["SFT train set"] == str(sft_train_set)
    assert values["Teacher rollout pass"] == "22 / 26"
    grades_path = Path("artifacts/difficulty/task_grades.json")
    grades = json.loads(grades_path.read_text()) if grades_path.exists() else {}
    grades = {
        k: v for k, v in grades.items() if isinstance(v, dict) and v.get("role") != "example"
    }
    assert values["Student Pass@k"] == f"{len(grades)} / {verified}"
    sd_table = snapshot["student_difficulty"]
    assert len(sd_table["rows"]) == verified
    sd_keys = [c["key"] for c in sd_table["columns"]]
    assert sd_keys[sd_keys.index("allocation")] == sd_keys[sd_keys.index("split") - 1]
    assert "route" not in sd_keys
    sd_labels = {c["key"]: c["label_zh"] for c in sd_table["columns"]}
    assert sd_labels["allocation"] == "分配"
    for row in sd_table["rows"]:
        assert row["allocation"] != "teacher_sft"
        assert row["allocation"] in {"sft", "rl", "discard", "unrated"}
    chart_titles = [c["title_en"] for c in snapshot["profile_charts"]]
    assert chart_titles[0] == "Module-level distribution"
    assert snapshot["profile_charts"][0]["title_zh"] == "模块级别分布"
    assert "Teacher rollout difficulty (train)" not in chart_titles
    assert "Tool turns per train task" not in chart_titles
    stages = [row["stage_en"] for row in snapshot["stages"]["rows"]]
    assert stages[0] == "ingest"
    assert stages[-1] == "split"
    previous = None
    for row in snapshot["stages"]["rows"]:
        upstream = int(row["input"].replace(",", ""))
        downstream = int(row["output"].replace(",", ""))
        assert downstream <= upstream
        if previous is not None:
            assert upstream == previous
        previous = downstream
    assert len(snapshot["samples"]["rows"]) == verified
    assert {row["scope"] for row in snapshot["samples"]["rows"]} == {
        "single-module",
        "multi-module",
    }


def test_data_view_merges_verified_sft_and_rl_pools():
    import pyarrow.parquet as pq

    snapshot = build_actual_data_snapshot()
    if not snapshot["available"]:
        pytest.skip("local data artifacts not generated")
    art = Path("artifacts")
    verified = _line_count(art / "verified.jsonl")
    sft_train_set = _line_count(art / "sft" / "train_set.jsonl")
    rl_counts = {}
    for split in ("train", "val", "test"):
        pq_path = art / "rl" / f"{split}.parquet"
        rl_counts[split] = pq.read_table(pq_path).num_rows if pq_path.exists() else 0
    rl_total = sum(rl_counts.values())
    kpis = {item["label_en"]: item["value"] for item in snapshot["kpis"]}
    assert kpis["RL task pool"] == str(rl_total)

    browser = snapshot["dataset_browser"]
    assert browser["title_en"] == "Data view" and browser["title_zh"] == "数据视图"
    col_keys = [c["key"] for c in browser["columns"]]
    assert col_keys[col_keys.index("allocation")] == col_keys[col_keys.index("split") - 1]
    assert "route" not in col_keys
    filter_keys = {f["key"] for f in browser["filters"]}
    assert {"pool", "scope", "allocation", "split", "difficulty", "tb_kind"} <= filter_keys

    pool_samples: dict[str, list[dict]] = {}
    for sample in browser["samples"]:
        pool_samples.setdefault(sample["facets"]["pool"], []).append(sample)
        facets = sample["facets"]
        assert facets["allocation"] != "teacher_sft"
        detail_labels = [d["label_en"] for d in sample["details"]]
        assert detail_labels.index("Allocation") < detail_labels.index("Split")
    assert len(pool_samples.get("verified", [])) == verified
    assert len(pool_samples.get("sft", [])) == sft_train_set
    assert len(pool_samples.get("rl", [])) == rl_total
    if rl_total:
        assert rl_total > 0
    sft_details = pool_samples["sft"][0]["details"]
    assert any(d["label_zh"] == "完整 rollout" and d["value"] for d in sft_details)


def test_actual_training_snapshot_reads_opsd_report():
    snapshot = build_actual_training_snapshot()
    if not snapshot["available"]:
        pytest.skip("local OPSD report not generated")
    values = {item["label_en"]: item["value"] for item in snapshot["kpis"]}
    assert values["Local OPSD"] == "passed"
    assert snapshot["steps"]["rows"]
    assert snapshot["steps"]["rows"][0]["task"] == "sc-10"
    assert snapshot["steps"]["rows"][0]["tokens"] == "24"
    assert snapshot["sft"]["rows"]
    assert snapshot["rl"]["rows"]
    providers = {row["provider"] for row in snapshot["opd_cloud"]["rows"]}
    assert providers == {"PyTRIO", "Alibaba Cloud Bailian"}


def test_actual_dashboard_telemetry_covers_all_lifecycle_stages():
    telemetry = build_actual_dashboard_telemetry()
    if not telemetry["data"]["available"]:
        pytest.skip("local data artifacts not generated")
    assert telemetry["meta"]["kind"] == "actual_local_run"
    for stage in (
        "data",
        "annotation",
        "model",
        "training",
        "inference",
        "harness",
        "eval",
        "safety",
        "ops",
    ):
        assert telemetry[stage]["available"] is True, stage
        assert telemetry[stage]["kpis"], stage
