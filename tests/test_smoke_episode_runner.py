"""CPU tests for the deterministic smoke episode (golden patch, recorded tools)."""

from __future__ import annotations

import json
import pathlib
import re
import threading
import urllib.request

import pytest

from rtlcodingagent.harness.agent_loop import extract_rtl
from rtlcodingagent.harness.dashboard_actuals import build_actual_dashboard_telemetry
from rtlcodingagent.harness.smoke_dashboard import dashboard_link
from rtlcodingagent.harness.smoke_episode_runner import (
    RecordedSandbox,
    load_profile,
    load_smoke_task,
    run_smoke,
)
from rtlcodingagent.harness.user_feedback_collector import (
    FeedbackValidationError,
    append_feedback,
    export_augmentation_candidates,
    feedback_summary,
    make_feedback_server,
    update_feedback_status,
)

PROFILE_PATH = pathlib.Path("data/smoke/smoke_profile.yaml")


def _profile(out_dir: pathlib.Path) -> dict:
    profile = load_profile(PROFILE_PATH)
    profile["out_dir"] = str(out_dir)
    return profile


def _student_grades_and_k_label() -> tuple[dict, str]:
    root = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "difficulty"
    grades_path = root / "task_grades.json"
    summary_path = root / "summary.json"
    raw = json.loads(grades_path.read_text(encoding="utf-8")) if grades_path.exists() else {}
    grades = {
        str(k): v
        for k, v in raw.items()
        if isinstance(v, dict) and v.get("role") != "example"
    }
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    scheme = str(summary.get("scheme") or "pass@3")
    return grades, f"Pass@{scheme.rsplit('@', 1)[-1]}"


def test_load_smoke_task_resolves_ground_truth_file():
    profile = load_profile(PROFILE_PATH)
    task = load_smoke_task(profile["task"])
    assert task["extra_info"]["id"] == "smoke-counter8"
    assert task["extra_info"]["top"] == "counter8"
    assert "ground_truth_file" not in task["reward_model"]
    assert "@cocotb.test()" in task["reward_model"]["ground_truth"]


def test_extract_rtl_unwraps_fenced_verilog():
    text = "Here is the module:\n```verilog\nmodule counter8; endmodule\n```\n"
    assert extract_rtl(text) == "module counter8; endmodule\n"
    assert extract_rtl("module counter8; endmodule") == "module counter8; endmodule\n"


def test_golden_smoke_episode_passes_acceptance(tmp_path):
    profile = _profile(tmp_path)
    report = run_smoke(profile, with_model=False, live_sandbox=False, out_dir=tmp_path)
    assert report["ok"] is True
    assert report["tier"] == "golden"
    assert report["gate"] == "ppa"
    assert report["reward"] == 1.0
    assert all(report["acceptance"].values())

    trace = json.loads((tmp_path / "episode-trace.json").read_text(encoding="utf-8"))
    assert trace["task_id"] == "smoke-counter8"
    assert "module counter8" in trace["final_rtl"]

    tools = [call["tool"] for call in report["tool_calls"]]
    assert tools == ["compile", "sim", "sim", "ppa"]
    assert all(call["top"] == "counter8" for call in report["tool_calls"])


def test_dashboard_renders_report_and_file_link(tmp_path):
    profile = _profile(tmp_path)
    report = run_smoke(profile, with_model=False, live_sandbox=False, out_dir=tmp_path)

    page = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    ui_page = page.split('data-stage-panel="docs"', 1)[0]
    assert report["task_id"] in page
    assert report["tier"] in page
    assert "<title>💻 RTL Coding Agent</title>" in page
    assert '<header class="top"><div class="header-copy">' in page
    assert (
        '<a class="header-github" href="https://github.com/jerrylitech/RTLCodingAgent" '
        'target="_blank" rel="noreferrer" aria-label="RTLCodingAgent on GitHub">'
        '<svg class="github-icon"'
    ) in page
    assert "</svg><span>RTLCodingAgent</span></a>" in page
    assert 'class="page-eyebrow"' not in page and 'class="run-meta"' not in page
    assert 'class="page-subtitle"' not in page
    assert "Profile local-smoke" not in page
    assert '<h3 class="doc-title"' in page
    assert '<div class="doc-body doc-lang" lang="en"><h2' not in page
    assert '<div class="doc-body doc-lang" lang="zh"><h2' not in page
    assert 'class="file-source"' in page
    assert "section-jump" in page
    assert "section-jump-label" not in page and "On this page" not in page
    assert "function updateSectionJump" in page
    assert "function requestSectionJumpUpdate" in page
    assert 'window.addEventListener("scroll", requestSectionJumpUpdate' in page
    assert 'data-zh="数据"' in page
    assert 'data-zh="运维"' in page
    assert page.count('data-stage-tab="') == 13
    assert page.count('data-stage-panel="') == 13
    assert 'data-stage-tab="data"' in page and 'data-stage-tab="ops"' in page
    assert 'data-stage-tab="annotation"' in page and 'data-stage-panel="annotation"' in page
    assert 'data-stage-tab="feedback"' in page and 'data-stage-panel="feedback"' in page
    assert 'data-stage-tab="people"' in page and 'data-stage-panel="people"' in page
    assert 'data-stage-tab="smoke"' not in page and 'data-stage-panel="smoke"' not in page
    assert 'data-stage-tab="docs"' in page and 'data-stage-panel="docs"' in page
    assert 'data-stage-tab="test"' in page and 'data-stage-panel="test"' in page
    data_panel = page.split('data-stage-panel="data"', 1)[1].split('data-stage-panel="model"', 1)[0]
    training_panel = page.split('data-stage-panel="training"', 1)[1].split(
        'data-stage-panel="inference"', 1
    )[0]
    assert "Training data views" not in data_panel and "训练数据视图" not in data_panel
    assert "Training data views" in training_panel and "训练数据视图" in training_panel
    assert page.index('data-stage-tab="docs"') < page.index('data-stage-tab="test"')
    assert page.index('data-stage-tab="ops"') < page.index('data-stage-tab="annotation"')
    assert "data-stage-sep" in page
    assert 'id="task-toggle"' in page and 'id="task-menu"' in page
    assert 'data-task-choice="example"' in page and 'data-task-choice="test"' in page
    assert re.search(r'data-task-choice="\d{8}-\d{4}', page) is None
    assert 'data-task-choice="20261226"' not in page
    assert 'data-task-choice="pipeline"' not in page
    assert page.count('data-task-panel="example"') == 8
    assert page.count('data-task-panel="test"') == 8
    assert 'id="task-add-toggle"' in page and 'id="task-add-form"' in page
    assert "M3.5 7.5a2 2 0 0 1 2-2h4l2 2h7" in page
    assert page.index('id="lang-toggle"') < page.index('id="task-toggle"')
    assert page.index('id="task-toggle"') < page.index('id="account-toggle"')
    assert 'class="docs-frame"' not in page
    assert "<iframe" not in page
    assert 'class="docs-browser"' in page
    assert page.count('<button class="docs-nav-btn') == 20
    assert page.count('<article class="doc-panel"') == 20
    assert page.count('<div class="docs-group"') == 9
    for group_label in (
        "System Design",
        "系统设计",
        "1 / DATA",
        "2 / MODEL",
        "3 / TRAINING",
        "4 / INFERENCE",
        "5 / HARNESS",
        "6 / EVAL",
        "7 / SAFETY",
        "8 / OPS",
    ):
        assert group_label in page
    assert ">打开 " not in ui_page
    assert ui_page.count('class="header-github"') == 1
    assert "episode-trace.json" in page
    assert "opsd_report.json" in page
    assert "launch_vllm.sh" in page
    assert "harness_registry.py" in page
    assert "manifest.json" in page
    assert 'data-doc-target="readme"' in page
    assert 'data-en="💻 RTL Coding Agent" data-zh="💻 RTL Coding Agent"' in page
    assert 'data-en="Analysis" data-zh="分析"' in page
    assert ".dataset-dialog-body table { font-size: 12px; table-layout: fixed; }" in page
    assert ".dataset-dialog-body td { vertical-align: top; overflow-wrap: anywhere; }" in page
    assert 'data-doc-panel="readme"' in page and 'data-doc-panel="tutorial"' in page
    assert 'class="doc-source-link"' in page
    assert 'class="doc-body doc-lang" lang="en"' in page
    assert 'class="doc-body doc-lang" lang="zh"' in page
    assert "../../docs/" not in page
    assert 'href="#doc-architecture"' in page
    assert "github.com/jerrylitech/RTLCodingAgent/blob/main/docs/architecture.md" in page
    assert page.count('class="ref-banner"') == 0
    assert (
        "README.md and docs/*.md, grouped by System Design and the eight lifecycle stages."
        not in page
    )
    assert "README.md 与 docs/*.md，按系统设计与八个生命周期阶段分组。" not in page
    assert "<p>English: <a" not in page
    assert "dataset-budget.yaml 固定种子生成" not in page
    assert "不是本次本地实测结果" not in page
    assert "stage-index" not in page
    assert "01 / " not in page
    assert "tab-number" not in page
    assert ">01<" not in page and ">08<" not in page
    assert 'class="snapshot-bar"' not in page
    assert "Reference scale snapshot" not in page
    assert "参考规模快照" not in page
    assert "TensorBoard tags" not in page
    assert "（TensorBoard 标签）" not in page
    assert "(live measurement)" not in page and "（实测）" not in page
    test_panel = page.split('data-stage-panel="test"', 1)[1]
    assert test_panel.count('data-en="Test" data-zh="测试">Test</button>') == 8
    assert test_panel.count('data-en="View" data-zh="查看">View</button>') == 8
    assert test_panel.count('data-test-run="') == 8
    assert test_panel.count('data-stage-jump="') == 8
    assert 'class="actions"' not in test_panel
    for key in ("data", "model", "training", "inference", "harness", "eval", "safety", "ops"):
        assert f'data-test-run="{key}"' in test_panel
        assert f'data-stage-jump="{key}"' in test_panel
    assert "run data test" not in page
    assert "function createTestTask" in page
    assert "pad2(date.getDate())" in page and "pad2(date.getHours())" in page
    assert "Unit tests" in test_panel and "单元测试" in test_panel
    assert "Stage tests" not in test_panel and "阶段测试" not in test_panel
    assert 'data-en="Stage" data-zh="阶段"' in test_panel
    assert 'data-en="Description" data-zh="说明"' in test_panel
    assert 'data-en="Test" data-zh="测试"' in test_panel
    assert 'data-en="Result" data-zh="结果"' in test_panel
    assert "Runs the local RTL data pipeline smoke profile" in test_panel
    assert "运行本地 RTL 数据管线 smoke profile" in test_panel
    assert "run data smoke" not in page
    test_task_only = "\n".join(
        chunk.split('data-task-panel="', 1)[0]
        for chunk in page.split('data-task-panel="test"')[1:]
    )
    assert "sft/train_loss" not in test_task_only and "sft/tokens_per_second" not in test_task_only
    assert "sft/mfu" not in test_task_only and "rl/reward_mean" not in test_task_only
    assert "sandbox_p95_s" not in test_task_only
    assert 'class="scalar-grid"' not in test_task_only and 'class="scalar"' not in test_task_only
    assert 'class="kpi-grid"' in page
    assert 'viewBox="0 0' in page
    assert "Module-level distribution" in page and "模块级别分布" in page
    assert "Spec length distribution (chars)" in page
    assert "Design code length distribution (chars)" in page
    _, k_label = _student_grades_and_k_label()
    assert f"Student {k_label} difficulty" in test_task_only
    assert "Teacher rollout difficulty (train)" not in test_task_only
    assert "Tool turns per train task" not in test_task_only
    assert "candidate preview" not in test_task_only
    assert "scale-telemetry.json" in page
    assert 'id="lang-toggle"' in page
    assert 'class="globe-icon"' in page
    assert 'role="menu"' in page and 'id="lang-menu"' in page
    assert 'data-lang-choice="en"' in page and 'data-lang-choice="zh"' in page
    assert page.index('id="lang-toggle"') < page.index('id="account-toggle"')
    assert 'id="account-toggle"' in page
    assert 'class="account-icon"' in page
    assert 'id="account-menu"' in page
    assert 'id="account-login"' in page and 'id="account-logout"' in page
    assert 'id="account-switch"' in page and 'id="account-switch-list"' in page
    assert 'data-account-action="switch"' in page
    assert 'data-account-action="login"' in page and 'data-account-action="logout"' in page
    assert 'data-switch-user="u-admin"' in page
    assert 'data-switch-user="u-annotator"' in page
    assert 'data-switch-user="u-experience"' in page
    assert 'data-switch-role="u-admin"' in page
    assert "Switch account" in page and "切换账号" in page
    assert 'id="login-dialog"' in page and 'id="login-form"' in page
    assert 'id="signed-out"' in page
    assert 'id="no-access"' in page
    assert 'id="account-reset"' not in page
    assert 'data-account-action="reset"' not in page
    assert "Reset demo roles and permissions" not in page
    assert "重置示例角色与权限" not in page
    assert 'id="dashboard-config"' in page
    assert 'const languageKey = sessionKey + "-language";' in page
    assert "history.replaceState" in page
    assert "window.location.hash.slice(1)" in page
    assert 'id="identity-toggle"' not in page
    assert "data-identity-choice" not in page
    assert "overflow: visible;" in page
    assert 'data-user-role="u-admin"' in page
    assert 'data-user-role="u-annotator"' in page
    assert 'data-user-role="u-experience"' in page
    assert 'const statusOverrideKey = sessionKey + "-statuses";' in page
    assert 'data-user-status="u-admin"' in page
    assert '<select class="role-select" data-user-status="u-admin"' in page
    assert 'data-en="Enabled" data-zh="启用"' in page
    assert 'data-en="Disabled" data-zh="停用"' in page
    assert '<span class="pill" data-user-status=' not in page
    assert 'data-user-permission="u-admin"' in page
    assert "data-user-session" not in page
    assert "data-user-extra-permission" not in page
    assert "Chen Jie" in page and "Lin Yu" in page and "Wang Hao" in page
    assert 'data-zh="管理员"' in page and 'data-zh="标注员"' in page and 'data-zh="体验官"' in page
    assert "Experiencer" in page
    assert "Reviewer" in page and "Researcher" in page and "Operator" in page
    assert 'data-zh="审核员"' in page and 'data-zh="研究员"' in page and 'data-zh="运维员"' in page
    assert '<option value="reviewer"' in page
    assert '<option value="researcher"' in page
    assert '<option value="operator"' in page
    assert "Experience officer" not in page
    assert "experience_officer" not in page
    assert '"permissions":["data","annotation","eval","docs"]' in page
    assert (
        '"permissions":["data","model","training","inference","harness","eval","safety","test","docs"]'
        in page
    )
    assert (
        '"permissions":["inference","harness","eval","safety","ops","feedback","test","docs"]'
        in page
    )
    assert '"permissions":["data","annotation","docs"]' in page
    assert '"permissions":["feedback","docs"]' in page
    assert 'data-user-permission="u-admin" value="data" checked>' in page
    assert 'data-user-permission="u-admin" value="data" checked disabled' not in page
    assert "permission-option default" not in page
    assert "Grant extra permissions" not in page and "增加额外权限" not in page
    assert "All tabs" not in ui_page and "全部标签" not in ui_page
    assert 'data-en="Permissions" data-zh="权限"' in page
    assert 'data-en="Status" data-zh="状态"' in page
    assert 'data-en="Scope" data-zh="范围"' in page
    assert "data-user-action" not in page
    for heading in (
        "Model and training configs",
        "Model runs",
        "Serving and rollout",
        "Endpoint defaults",
        "OPD rollout config",
        "Harness overview",
        "Episode turns",
        "Harness registry",
        "Tool schemas",
        "Eval summary",
        "Baseline suites",
        "Frozen internal benchmark",
        "Safety checks",
        "Probe values",
        "Contamination policy",
        "Ops overview",
        "Stage timings",
        "Trace spans",
        "Telemetry services",
        "Alert rules",
        "Annotation queue",
        "Data pipeline",
        "Stage counts",
        "Split counts",
        "Data view",
        "Student difficulty",
    ):
        assert heading in page
    assert 'data-en="Memory" data-zh="记忆"' not in test_task_only
    assert 'data-en="Orchestration" data-zh="编排"' not in test_task_only
    assert 'data-en="Tools" data-zh="工具"' not in test_task_only
    assert "Personnel management" in page and "Role permissions" in page
    assert "no server database" not in ui_page
    assert "未接入服务端数据库" not in ui_page
    assert "rtl-dashboard-session" in page
    assert "EN | 中文" not in page
    assert "data-copy=" in page
    assert "data-toggle=" in page
    assert 'role="tablist"' in page and 'role="tabpanel"' in page
    assert 'aria-controls="data"' in page and 'aria-labelledby="tab-data"' in page
    assert "ArrowRight" in page and "ArrowLeft" in page
    assert "data-table-filter" not in page
    assert "Filter rows in this stage" not in page
    assert "data-dataset-browser" in page
    assert "data-dataset-filter" in page
    assert "data-dataset-row" in page
    assert "data-dataset-dialog" in page
    assert "data-dataset-reset" in page
    assert "showModal" in page
    assert 'data-dataset-filter="scope"' in page
    assert 'data-dataset-filter="split"' in page
    assert 'data-dataset-filter="tb_kind"' in page
    assert 'data-dataset-filter="pool"' in page
    assert 'data-dataset-filter="allocation"' in page
    assert 'data-dataset-filter="reviewer"' not in test_task_only
    data_panel = page.split('data-stage-panel="data"', 1)[1].split('data-stage-panel="model"', 1)[0]
    annotation_panel = page.split('data-stage-panel="annotation"', 1)[1].split(
        'data-stage-panel="feedback"', 1
    )[0]
    assert "data-dataset-browser" in data_panel
    assert "data-dataset-browser" not in annotation_panel
    assert "sc-01" in annotation_panel
    assert "Port alignment" in annotation_panel
    assert "Data pipeline" in page
    assert "Local training smoke" not in page
    assert "SFT" in page and "OPD" in page and "RL" in page
    assert "PyTRIO" in page and "Alibaba Cloud Bailian" in page
    assert "Local verified corpus" in page
    assert "Dataset distributions" in page
    assert "Data view" in page and "数据视图" in page
    assert "Token length profile" not in test_task_only
    assert "Task type distribution" not in test_task_only
    assert "Difficulty profile" not in test_task_only
    assert "Subset kind profile" not in test_task_only
    for removed_attr in (
        'data-en="Mixing" data-zh="数据配比"',
        'data-en="Split manifest"',
        'data-en="Instruction spec"',
        'data-en="SFT train rows"',
        'data-en="RL train pool rows"',
        'data-en="Dataset browser"',
    ):
        assert removed_attr not in data_panel
    model_panel = page.split('data-stage-panel="model"', 1)[1].split(
        'data-stage-panel="training"', 1
    )[0]
    assert 'class="detail-row"' in data_panel
    assert 'class="detail-row"' in model_panel
    assert "data-detail-json=" in data_panel and "data-detail-json=" in model_panel
    detail_rows = page.count('class="detail-row"')
    assert detail_rows > 0
    assert page.count('data-detail-row="') == detail_rows
    assert page.count('data-detail-title="') == detail_rows
    assert page.count('data-detail-json="') == detail_rows
    assert 'id="row-detail-dialog"' in page
    assert "data-row-detail-prev" in page and "data-row-detail-next" in page
    assert "data-row-detail-copy" in page and "data-row-detail-close" in page
    assert "user 消息" in data_panel and "assistant 消息" in data_panel
    assert "Student difficulty" in data_panel
    assert 'data-en="Data mixing" data-zh="数据配比"' in data_panel
    assert "RL 跨任务桶配比" in data_panel and "SFT 来源与形态配比" in data_panel
    assert "配比口径与黄金配比" in data_panel
    assert "rtl-repair" in data_panel and "tb-gen" in data_panel and "syn-recipe" in data_panel
    assert "配比与分配" not in data_panel
    assert "本地模型实测" not in data_panel and "(local model)" not in data_panel
    assert "仅中题" not in data_panel and "(medium-only)" not in data_panel
    assert "Student passes" in data_panel
    assert 'data-en="Allocation" data-zh="分配"' in data_panel
    assert "teacher_sft" not in data_panel
    assert "unfiltered candidate rows" not in data_panel
    assert "Design code" in data_panel and "Test code" in data_panel
    assert "Design code chars" in data_panel
    assert "五要素 Instruction 规范" not in data_panel
    assert "Full rollout" in data_panel
    assert 'data-en="RL train pool rows"' not in data_panel
    assert 'data-en="SFT train rows"' not in data_panel
    assert "Original config" in page and "Original script" in page
    assert "Tool call" in page and "Tool result" in page
    assert page.count('<div class="mermaid-diagram" data-mermaid>') == 10
    assert page.count('<pre class="mermaid-source" hidden>') == 10
    assert "function renderMermaid" in page
    assert "function mermaidOrthogonalRoute" in page
    assert "function mermaidPlaceLabel" in page
    assert 'id="feedback-form"' in page
    assert "http://127.0.0.1:8787/feedback" in page
    assert "localStorage" in page and "rtl-feedback-queue" in page
    assert "data-feedback-download" in page
    assert "Feedback and augmentation" in page
    assert "Verified feedback" in page
    assert "Feedback submission" in page
    ops_panel = page.split('data-stage-panel="ops"', 1)[1].split(
        'data-stage-panel="annotation"', 1
    )[0]
    feedback_panel = page.split('data-stage-panel="feedback"', 1)[1].split(
        'data-stage-panel="people"', 1
    )[0]
    people_panel = page.split('data-stage-panel="people"', 1)[1].split(
        'data-stage-panel="docs"', 1
    )[0]
    assert 'id="feedback-form"' not in ops_panel
    assert "Feedback and augmentation" in ops_panel
    assert "fb-smoke-001" in ops_panel
    assert 'id="feedback-form"' in feedback_panel
    assert "Verified feedback" in feedback_panel
    assert "fb-smoke-001" in feedback_panel
    assert 'data-user-role="u-admin"' in people_panel
    assert 'id="feedback-form"' not in people_panel
    assert "Repository credentials are never requested." not in feedback_panel
    assert "Audio and repository credentials" not in page
    assert "表单不收集音频" not in page
    assert "·" not in page
    assert "Final RTL" in page
    assert "module counter8" in page  # final RTL rendered
    assert "compile" in page  # tool calls rendered
    assert "data-dataset-search" in page
    assert "data-dataset-prev" in page and "data-dataset-next" in page
    assert "data-dataset-copy" in page
    assert 'class="hist-row"' in page and 'class="hist-fill"' in page
    assert "data-feedback-queue-panel" in page
    assert "data-feedback-export-queue" in page
    assert "ensureSectionJump" in page
    assert "back-to-top" in page
    assert 'data-copy-target="final-rtl"' in page

    telemetry = json.loads((tmp_path / "scale-telemetry.json").read_text(encoding="utf-8"))
    assert telemetry["meta"]["kind"] == "actual_local_run"
    assert telemetry["meta"]["schema_version"] == 1
    assert telemetry["meta"]["source"] == "local artifacts and repository configs"
    assert set(telemetry) >= {
        "meta",
        "data",
        "annotation",
        "model",
        "training",
        "inference",
        "harness",
        "eval",
        "safety",
        "ops",
    }
    data = telemetry["data"]
    assert data["available"] is True
    data_kpis = {item["label_en"]: item["value"] for item in data["kpis"]}

    def _lc(path: pathlib.Path) -> int:
        if not path.exists():
            return 0
        return sum(
            1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        )

    art_dir = pathlib.Path("artifacts")
    verified_count = _lc(art_dir / "verified.jsonl")
    sft_split_counts = [_lc(art_dir / "sft" / f"{s}.jsonl") for s in ("train", "val", "test")]
    sft_set_count = _lc(art_dir / "sft" / "train_set.jsonl")
    import pyarrow.parquet as pq

    rl_total_count = sum(
        pq.read_table(art_dir / "rl" / f"{s}.parquet").num_rows
        for s in ("train", "val", "test")
        if (art_dir / "rl" / f"{s}.parquet").exists()
    )
    assert data_kpis["Local verified corpus"] == str(verified_count)
    assert data_kpis["Local splits"] == " / ".join(str(c) for c in sft_split_counts)
    assert data_kpis["SFT train set"] == str(sft_set_count)
    assert data_kpis["Teacher rollout pass"] == "22 / 26"
    grades, k_label = _student_grades_and_k_label()
    assert data_kpis["Student Pass@k"] == f"{len(grades)} / {verified_count}"
    assert data_kpis["RL task pool"] == str(rl_total_count)
    view_sample_count = len(data["dataset_browser"]["samples"])
    assert view_sample_count == verified_count + sft_set_count + rl_total_count
    assert test_task_only.count('class="dataset-row"') == view_sample_count
    assert test_task_only.count('class="dataset-dialog"') == view_sample_count
    assert [row["stage_en"] for row in data["stages"]["rows"]][:2] == [
        "ingest",
        "normalize",
    ]
    assert data["stages"]["rows"][-1]["stage_en"] == "split"
    previous = None
    for row in data["stages"]["rows"]:
        upstream = int(row["input"].replace(",", ""))
        downstream = int(row["output"].replace(",", ""))
        assert downstream <= upstream
        if previous is not None:
            assert upstream == previous
        previous = downstream
    assert [chart["title_en"] for chart in data["profile_charts"]] == [
        "Module-level distribution",
        "Spec length distribution (chars)",
        "Design code length distribution (chars)",
        f"Student {k_label} difficulty",
    ]
    browser = data["dataset_browser"]
    assert browser["title_en"] == "Data view" and browser["title_zh"] == "数据视图"
    verified_samples = [s for s in browser["samples"] if s["facets"]["pool"] == "verified"]
    sft_samples = [s for s in browser["samples"] if s["facets"]["pool"] == "sft"]
    rl_samples = [s for s in browser["samples"] if s["facets"]["pool"] == "rl"]
    assert len(verified_samples) == verified_count
    assert len(sft_samples) == sft_set_count
    assert len(rl_samples) == rl_total_count
    assert len(browser["samples"]) == view_sample_count
    col_keys = [c["key"] for c in browser["columns"]]
    assert col_keys[col_keys.index("allocation")] == col_keys[col_keys.index("split") - 1]
    assert "route" not in col_keys
    assert {item["key"] for item in browser["filters"]} == {
        "pool",
        "scope",
        "allocation",
        "split",
        "difficulty",
        "tb_kind",
    }
    assert set(col_keys) == {
        "id",
        "pool",
        "module",
        "scope",
        "allocation",
        "split",
        "difficulty",
        "student_pass",
        "size",
    }
    assert all(
        {"pool", "scope", "allocation", "split", "difficulty", "tb_kind"} <= set(sample["facets"])
        and sample["details"]
        and sample["facets"]["allocation"] != "teacher_sft"
        for sample in browser["samples"]
    )
    assert all(
        any(detail["label_en"] == "Design code" and detail["value"] for detail in sample["details"])
        and any(
            detail["label_en"] == "Test code" and detail["value"] for detail in sample["details"]
        )
        and {"规格", "设计代码", "测试代码", "设计代码 字符"}
        <= {detail["label_zh"] for detail in sample["details"]}
        for sample in verified_samples
    )
    for sample in browser["samples"]:
        detail_labels = [d["label_en"] for d in sample["details"]]
        assert detail_labels.index("Allocation") < detail_labels.index("Split")
    assert {sample["facets"]["scope"] for sample in verified_samples} == {
        "single-module",
        "multi-module",
    }
    assert {sample["facets"]["split"] for sample in verified_samples} == {
        "train",
        "val",
        "test",
    }
    diff_values = [
        detail["value"]
        for sample in verified_samples
        for detail in sample["details"]
        if detail["label_en"] == "Difficulty"
    ]
    expected_diffs = [
        str(
            (grades.get(sample["sample_id"].removeprefix("verified:")) or {}).get("difficulty")
            or "unrated"
        )
        for sample in verified_samples
    ]
    assert diff_values == expected_diffs
    annotation = telemetry["annotation"]
    assert all(
        row["difficulty"] in {"easy", "medium", "hard", "unrated"}
        for row in annotation["tasks"]["rows"]
    )
    assert annotation["available"] is True
    annotated_count = _lc(art_dir / "annotated.jsonl")
    aligned_rows = [
        json.loads(line)
        for line in (art_dir / "aligned.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    aligned_ok_count = sum(1 for row in aligned_rows if row.get("align_ok"))
    assert len(annotation["tasks"]["rows"]) == annotated_count
    annotation_kpis = {item["label_en"]: item["value"] for item in annotation["kpis"]}
    assert annotation_kpis["Annotated tasks"] == str(annotated_count)
    assert annotation_kpis["Port alignment"] == f"{aligned_ok_count} / {len(aligned_rows)}"
    model = telemetry["model"]
    assert len(model["configs"]["rows"]) == 6
    assert all(row.get("Original config") for row in model["configs"]["rows"])
    assert any(
        row["config"] == "rtlcodingagent/train/configs/bailian_opd.yaml"
        for row in model["configs"]["rows"]
    )
    assert any(row["run"] == "Local OPSD" for row in model["runs"]["rows"])
    training = telemetry["training"]
    assert training["available"] is True
    assert training["steps"]["rows"][0]["task"] == "sc-10"
    assert training["steps"]["rows"][0]["tokens"] == "24"
    assert len(training["artifacts"]["rows"]) == 5
    inference = telemetry["inference"]
    assert len(inference["endpoints"]["rows"]) == 3
    assert all(row.get("Original script") for row in inference["endpoints"]["rows"])
    assert inference["rollout"]["rows"]
    assert all(row.get("Original config") for row in inference["rollout"]["rows"])
    harness = telemetry["harness"]
    assert {"available", "kpis", "turns", "harnesses", "tools"} <= set(harness)
    assert len(harness["turns"]["rows"]) == 4
    assert all(row.get("Tool call") and row.get("Tool result") for row in harness["turns"]["rows"])
    assert all(row.get("Final RTL") for row in harness["turns"]["rows"])
    assert {row["name"] for row in harness["harnesses"]["rows"]} == {"mimocode-agent", "codex-agent", "cc-agent"}
    assert [row["tool"] for row in harness["tools"]["rows"]] == ["compile", "sim", "ppa"]
    evaluation = telemetry["eval"]
    assert len(evaluation["suites"]["rows"]) == 3
    assert len(evaluation["internal"]["rows"]) == 6
    safety = telemetry["safety"]
    assert safety["available"] is True
    assert {row["check"] for row in safety["checks"]["rows"]} >= {
        "overlap_8gram",
        "disagree_kl_stripped",
    }
    ops = telemetry["ops"]
    assert ops["traces"]["rows"][0]["span_id"] == "smoke-span-001"
    assert ops["feedback"]["rows"][0]["id"] == "fb-smoke-001"
    assert len(ops["services"]["rows"]) == 4
    assert len(ops["alerts"]["rows"]) == 4

    link = dashboard_link(tmp_path)
    assert link.startswith("file://")
    assert link.endswith("/dashboard.html")


def _iter_tables(value):
    if isinstance(value, dict):
        if "columns" in value and "rows" in value:
            yield value
        for child in value.values():
            yield from _iter_tables(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_tables(child)


def _assert_standardized_schema(telemetry: dict) -> None:
    assert telemetry["meta"]["schema_version"] == 1
    tables = list(_iter_tables(telemetry))
    assert tables
    for table in tables:
        keys = [column["key"] for column in table["columns"]]
        assert len(keys) == len(set(keys))
        assert table["rows"]
        for row in table["rows"]:
            for column in table["columns"]:
                key = column["key"]
                fields = (
                    (f"{key}_en", f"{key}_zh") if column.get("format") == "bilingual" else (key,)
                )
                assert all(field in row for field in fields), key


def _assert_tables_aligned(page: str) -> None:
    assert "<th><th" not in page
    tables = re.findall(r"<table\b[^>]*>(.*?)</table>", page, flags=re.DOTALL)
    assert tables
    for table in tables:
        rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", table, flags=re.DOTALL)
        counts = []
        for row in rows:
            cells = re.findall(r"<(?:th|td)\b([^>]*)>", row)
            count = 0
            for attrs in cells:
                match = re.search(r'colspan="(\d+)"', attrs)
                count += int(match.group(1)) if match else 1
            counts.append(count)
        if counts:
            assert len(set(counts)) == 1, counts


def test_dashboard_schema_is_stable_and_aligned_with_docs(tmp_path):
    telemetry_a = build_actual_dashboard_telemetry()
    telemetry_b = build_actual_dashboard_telemetry()
    _assert_standardized_schema(telemetry_a)
    shots = []
    for stage in telemetry_a.values():
        if isinstance(stage, dict):
            shots.append(
                {
                    key: [column["key"] for column in value["columns"]]
                    for key, value in stage.items()
                    if isinstance(value, dict) and "columns" in value and "rows" in value
                }
            )
    stable = []
    for stage in telemetry_b.values():
        if isinstance(stage, dict):
            stable.append(
                {
                    key: [column["key"] for column in value["columns"]]
                    for key, value in stage.items()
                    if isinstance(value, dict) and "columns" in value and "rows" in value
                }
            )
    assert shots == stable

    profile = _profile(tmp_path)
    run_smoke(profile, with_model=False, live_sandbox=False, out_dir=tmp_path)
    page = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    _assert_tables_aligned(page)

    for funnel_stage in (
        "ingest",
        "normalize",
        "deduplicate",
        "annotate",
        "align_ports",
        "verify_dual_sim",
        "split",
    ):
        assert funnel_stage in page
    assert 'class="funnel-bar"' in page
    assert 'class="bar drop"' in page
    _, k_label = _student_grades_and_k_label()
    for evidence in (
        "Local verified corpus",
        "Dataset distributions",
        "Data view",
        "Module-level distribution",
        "Spec length distribution (chars)",
        "Design code length distribution (chars)",
        f"Student {k_label} difficulty",
        "Student difficulty",
        "sc-10",
        "qwen3.5-9b",
        "Qwen/Qwen3.5-9B",
        "SandboxSimP95High",
        "smoke-span-001",
        "fb-smoke-001",
        "Contamination policy",
        "Harness registry",
        "Baseline suites",
        "Frozen internal benchmark",
    ):
        assert evidence in page


def test_recorded_sandbox_replays_fixture_values():
    recorded = RecordedSandbox(
        results={
            "compile": {"ok": True},
            "sim": {"icarus": {"passed": True, "tests": 3}, "verilator": {"passed": True}},
            "ppa": {"area": 420.0, "wns_ns": 0.85, "power_mw": 1.2},
        }
    )
    assert recorded.compile({"dut.v": "x"}, top="counter8").ok is True
    assert recorded.sim({"dut.v": "x"}, top="counter8", simulator="verilator").passed is True
    assert recorded.ppa({"dut.v": "x"}, top="counter8").area == 420.0
    assert [call["tool"] for call in recorded.calls] == ["compile", "sim", "ppa"]


def _feedback_payload() -> dict:
    return {
        "feedback_id": "fb-test-1",
        "category": "bug",
        "severity": "medium",
        "stage": "inference",
        "task_id": "smoke-counter8",
        "gate": "ppa",
        "flow": "data -> model -> training -> inference",
        "trace_ref": "trace-4821",
        "summary": "PPA gate skipped after simulator disagreement",
        "details": "The reward ladder moved to synthesis despite dual-simulator disagreement.",
        "expected": "Quarantine the sample before synthesis.",
        "include_in_augmentation": True,
    }


def test_feedback_collector_validates_verifies_and_exports(tmp_path):
    store = tmp_path / "user-feedback.jsonl"
    record, created = append_feedback(store, _feedback_payload())
    assert created is True
    assert record["project"] == "rtl-coding-agent"
    assert record["status"] == "submitted"
    assert record["augmentation_candidate"] is False

    duplicate, created_again = append_feedback(store, _feedback_payload())
    assert created_again is False
    assert duplicate["feedback_id"] == "fb-test-1"

    updated = update_feedback_status(store, "fb-test-1", "verified", "reproduced on smoke run")
    assert updated["status"] == "verified"
    assert updated["augmentation_candidate"] is True

    export_path = tmp_path / "augmentation.jsonl"
    exported = export_augmentation_candidates(store, export_path)
    assert [row["feedback_id"] for row in exported] == ["fb-test-1"]
    assert export_path.read_text(encoding="utf-8").count("fb-test-1") == 1
    summary = feedback_summary([updated])
    assert summary["total"] == 1
    assert summary["by_status"]["verified"] == 1
    assert summary["augmentation_candidates"] == 1

    with pytest.raises(FeedbackValidationError):
        append_feedback(store, {**_feedback_payload(), "severity": "urgent"})


def test_feedback_collector_http_contract(tmp_path):
    store = tmp_path / "http-feedback.jsonl"
    server = make_feedback_server(store, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/feedback",
            data=json.dumps(_feedback_payload()).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
            assert response.status == 201
            assert body["created"] is True
            assert body["feedback_id"] == "fb-test-1"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as response:
            assert json.loads(response.read().decode("utf-8"))["status"] == "ok"
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/feedback/summary", timeout=5
        ) as response:
            summary = json.loads(response.read().decode("utf-8"))
            assert summary["total"] == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_feedback_table_and_dashboard_alignment(tmp_path):
    telemetry = build_actual_dashboard_telemetry()
    feedback = telemetry["ops"]["feedback"]
    assert [column["key"] for column in feedback["columns"]] == [
        "id",
        "status",
        "category",
        "severity",
        "stage",
        "task",
        "summary",
        "augmentation",
    ]
    assert len(feedback["rows"]) == 1
    row = feedback["rows"][0]
    assert row["id"] == "fb-smoke-001"
    assert row["status"] == "verified"
    assert row["augmentation"] == "yes"

    profile = _profile(tmp_path)
    run_smoke(profile, with_model=False, live_sandbox=False, out_dir=tmp_path)
    page = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    _assert_tables_aligned(page)
    assert "Feedback and augmentation" in page
    assert "Verified feedback" in page
    assert "Feedback submission" in page
    assert "fb-smoke-001" in page
    assert "7847" not in page  # no stray port typo
    assert "127.0.0.1:8787/feedback" in page


def test_project_site_uses_current_stage_numbering_and_plain_terms():
    docs = pathlib.Path("site/docs.html").read_text(encoding="utf-8")
    for label in (
        "1 / DATA",
        "2 / MODEL",
        "3 / TRAINING",
        "4 / INFERENCE",
        "5 / HARNESS",
        "6 / EVAL",
        "7 / SAFETY",
        "8 / OPERATIONS",
    ):
        assert label in docs
    assert "01 / " not in docs
    assert "production-grade factory" not in docs.lower()
    assert "provably works" not in docs.lower()
    assert "actually works" not in docs.lower()
    assert 'href="index.html"' in docs
    dashboard = pathlib.Path("site/dashboard.html").read_text(encoding="utf-8")
    index = pathlib.Path("site/index.html").read_text(encoding="utf-8")
    assert index == dashboard
    assert "<title>💻 RTL Coding Agent</title>" in dashboard
    assert 'name="viewport"' in dashboard
    assert dashboard.count("data-stage-tab=") == 13
    assert 'data-stage-tab="annotation"' in dashboard
    assert 'data-stage-tab="feedback"' in dashboard
    assert 'data-stage-tab="people"' in dashboard
    assert 'data-stage-tab="smoke"' not in dashboard
    assert 'data-stage-tab="docs"' in dashboard
    assert 'data-stage-tab="test"' in dashboard
    assert 'id="instruction-spec-editor"' not in dashboard
    assert 'data-en="Instruction spec"' not in dashboard
    assert "五要素 Instruction 规范" not in index
    assert 'id="task-toggle"' in dashboard
    assert 'class="docs-frame"' not in index
    assert "<iframe" not in index
    assert 'class="docs-browser"' in index
    assert "Data pipeline" in index
    assert "Local verified corpus" in index
    assert "Local training smoke" not in index
    assert "PyTRIO" in index and "Alibaba Cloud Bailian" in index
    assert 'id="account-toggle"' in dashboard
    assert 'id="login-dialog"' in dashboard
    assert "data-dataset-browser" in dashboard
    assert 'id="feedback-form"' in dashboard


def test_stage_sidebars_standardized_across_tasks_and_mermaid_pipeline(tmp_path):
    import re

    from rtlcodingagent.harness.smoke_dashboard import TASK_STAGE_KEYS
    from rtlcodingagent.harness.stage_sections import STAGE_SECTION_TITLES

    profile = _profile(tmp_path)
    run_smoke(profile, with_model=False, live_sandbox=False, out_dir=tmp_path)
    page = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    h2_pattern = re.compile(r'<h2 data-en="([^"]*)" data-zh="([^"]*)">')
    for key in TASK_STAGE_KEYS:
        stage_chunk = page.split(f'data-stage-panel="{key}"', 1)[1].split("data-stage-panel=", 1)[0]
        example_chunk = stage_chunk.split('data-task-panel="example"', 1)[1].split(
            'data-task-panel="', 1
        )[0]
        test_chunk = stage_chunk.split('data-task-panel="test"', 1)[1].split(
            'data-task-panel="', 1
        )[0]
        example_h2 = h2_pattern.findall(example_chunk)
        test_h2 = h2_pattern.findall(test_chunk)
        assert example_h2 == test_h2, key
        assert test_h2 == list(STAGE_SECTION_TITLES[key]), key

    data_panel = page.split('data-stage-panel="data"', 1)[1].split('data-stage-panel="model"', 1)[0]
    test_data_panel = data_panel.split('data-task-panel="test"', 1)[1]
    pipeline_section = test_data_panel.split('data-en="Data pipeline"', 1)[1].split(
        '<div class="section">', 1
    )[0]
    assert 'data-mermaid' in pipeline_section
    assert 'class="mermaid-source"' in pipeline_section


def test_agent_loop_early_stop_on_sim(monkeypatch):
    from types import SimpleNamespace

    from rtlcodingagent.harness import agent_loop

    class _FakeCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            tc = SimpleNamespace(
                id=f"tc-{self.calls}",
                type="function",
                function=SimpleNamespace(
                    name="sim",
                    arguments=json.dumps(
                        {"sources": {"dut.v": "module counter8; endmodule"}, "top": "counter8"}
                    ),
                ),
            )
            msg = SimpleNamespace(
                tool_calls=[tc],
                content="",
                model_dump=lambda exclude_none=True: {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": "sim", "arguments": tc.function.arguments},
                        }
                    ],
                },
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    fake_completions = _FakeCompletions()
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))
    fake_ret = SimpleNamespace(
        model_dump=lambda: {"metrics": {"passed": True}},
        content=json.dumps({"metrics": {"passed": True}}),
    )
    monkeypatch.setattr(agent_loop, "execute", lambda call, task: fake_ret)
    monkeypatch.setattr(agent_loop, "compute_reward", lambda rtl, task: (1.0, "sim_pass"))

    task = {"prompt": [{"role": "user", "content": "counter8"}], "extra_info": {"id": "t1"}}
    trace = agent_loop.run_episode(
        fake_client, "m", task, max_turns=5, early_stop_on_sim=True
    )
    assert fake_completions.calls == 1
    assert trace.final_rtl == "module counter8; endmodule"
