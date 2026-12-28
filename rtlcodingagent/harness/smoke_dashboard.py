"""Self-contained bilingual HTML dashboard for a local smoke episode.

Reads `artifacts/smoke/` (`smoke-report.json`, `episode-trace.json`), local
pipeline artifacts and repository configs, then writes `dashboard.html` plus
`scale-telemetry.json` next to them. The task switcher offers `example`
(reference-scale industrial budget snapshot) and `test` (latest local smoke
run, overwritten on every run under the fixed task key `test`). The DOCS tab
renders the bilingual Markdown documentation from `README.md` and `docs/*.md`
as grouped sub-documents.
"""

from __future__ import annotations

import json
import pathlib

from . import reference_stage_views as ref_views
from .dashboard_actuals import build_actual_dashboard_telemetry
from .dashboard_telemetry import build_dashboard_telemetry
from .dashboard_visual_components import (
    SCRIPT,
    STYLE,
    account_dialog,
    account_switcher,
    action_bar,
    bi,
    button,
    chart_grid,
    dashboard_config,
    dashboard_header,
    data_table,
    dataset_browser,
    docs_browser,
    esc,
    feedback_form,
    funnel_table,
    histogram_chart,
    kpi_grid,
    language_switcher,
    load_docs_sections,
    no_access_notice,
    personnel_management,
    render_table,
    row_detail_dialog,
    section,
    signed_out_notice,
    stage_panel,
    stage_tabs,
    subsection,
    task_panel,
    task_switcher,
    theme_switcher,
)
from .stage_sections import mermaid_diagram, stage_section

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
REPO_URL = "https://github.com/jerrylitech/RTLCodingAgent"
DOC_GROUPS = [
    {
        "title_en": "System Design",
        "title_zh": "系统设计",
        "slugs": ["readme", "architecture", "engineering-challenges", "tutorial"],
    },
    {
        "title_en": "1 / DATA",
        "title_zh": "1 / 数据",
        "slugs": [
            "data-spec",
            "data-splits",
            "dataset-budget",
            "scale-and-units",
            "ic-task-taxonomy",
        ],
    },
    {
        "title_en": "2 / MODEL",
        "title_zh": "2 / 模型",
        "slugs": ["model-selection", "eda-semantic-delta"],
    },
    {
        "title_en": "3 / TRAINING",
        "title_zh": "3 / 训练",
        "slugs": ["training-objectives", "reward-design"],
    },
    {
        "title_en": "4 / INFERENCE",
        "title_zh": "4 / 推理",
        "slugs": ["distributed"],
    },
    {
        "title_en": "5 / HARNESS",
        "title_zh": "5 / HARNESS",
        "slugs": ["context-ontology", "trajectory-schema"],
    },
    {
        "title_en": "6 / EVAL",
        "title_zh": "6 / 评测",
        "slugs": ["eval-signoff", "smoke-test"],
    },
    {
        "title_en": "7 / SAFETY",
        "title_zh": "7 / 安全",
        "slugs": ["safety-playbook"],
    },
    {
        "title_en": "8 / OPS",
        "title_zh": "8 / 运维",
        "slugs": ["ops-runbook"],
    },
]

STAGE_NAMES = {
    "data": ("DATA", "数据"),
    "model": ("MODEL", "模型"),
    "training": ("TRAINING", "训练"),
    "inference": ("INFERENCE", "推理"),
    "harness": ("HARNESS", "HARNESS"),
    "eval": ("EVAL", "评测"),
    "safety": ("SAFETY", "安全"),
    "ops": ("OPS", "运维"),
    "annotation": ("ANNOTATION", "标注"),
    "feedback": ("FEEDBACK", "反馈"),
    "people": ("PEOPLE", "人员"),
    "docs": ("DOCS", "文档"),
    "test": ("TEST", "测试"),
}

STAGE_ORDER = (
    "data",
    "model",
    "training",
    "inference",
    "harness",
    "eval",
    "safety",
    "ops",
    "annotation",
    "feedback",
    "people",
    "docs",
    "test",
)

TASK_STAGE_KEYS = (
    "data",
    "model",
    "training",
    "inference",
    "harness",
    "eval",
    "safety",
    "ops",
)


EXAMPLE_TASK_KEY = "example"
TEST_TASK_KEY = "test"


STAGE_TEST_COMMANDS = {
    "data": ("data", "数据", "make smoke"),
    "model": ("model", "模型", "SMOKE_WITH_MODEL=1 make smoke"),
    "training": ("training", "训练", "make smoke"),
    "inference": ("inference", "推理", "make smoke"),
    "harness": ("harness", "harness", "make smoke"),
    "eval": ("eval", "评测", "make smoke"),
    "safety": (
        "safety",
        "安全",
        (
            "python -m rtlcodingagent.harness.smoke_episode_runner "
            "--profile data/smoke/smoke_profile.yaml --live-sandbox"
        ),
    ),
    "ops": ("ops", "运维", "make smoke"),
}

STAGE_TEST_DESCRIPTIONS = {
    "data": (
        (
            "Runs the local RTL data pipeline smoke profile, including annotation, port "
            "alignment, dual simulation, and split outputs."
        ),
        "运行本地 RTL 数据管线 smoke profile，检查标注、端口对齐、双仿真与切分产物。",
    ),
    "model": (
        (
            "Runs the smoke profile with the model tier enabled to verify model client "
            "configuration and generation."
        ),
        "启用模型档位运行 smoke profile，检查模型客户端配置与生成。",
    ),
    "training": (
        "Shows default SFT -> RL training stages plus optional MOPD (off by default) and local OPSD reports.",
        "展示默认 SFT -> RL 训练阶段，以及默认关闭的可选 MOPD 与本地 OPSD 报告。",
    ),
    "inference": (
        (
            "Runs the smoke profile to verify local inference endpoint configuration and "
            "serving artifacts."
        ),
        "运行 smoke profile，检查本地推理端点配置与服务产物。",
    ),
    "harness": (
        "Runs the episode runner and validates the tool-call harness and trajectory trace.",
        "运行 episode runner，检查工具调用 harness 与轨迹。",
    ),
    "eval": (
        (
            "Runs the smoke profile and checks evaluation baselines and frozen internal "
            "benchmark outputs."
        ),
        "运行 smoke profile，检查评测基线与冻结内部基准输出。",
    ),
    "safety": (
        (
            "Runs the live sandbox episode with the safety profile and records pre-release "
            "gate evidence."
        ),
        "使用 live sandbox 运行 smoke episode，记录发布前安全门禁证据。",
    ),
    "ops": (
        "Runs the smoke profile and verifies telemetry, feedback, and ops artifacts.",
        "运行 smoke profile，检查遥测、反馈与运维产物。",
    ),
}


def dashboard_link(out_dir: pathlib.Path) -> str:
    """`file://` link to the dashboard page, printed to the terminal by the CLI."""
    return (out_dir / "dashboard.html").resolve().as_uri()


def _kv_rows(rows: list[dict]) -> str:
    body = "\n".join(
        f"<tr>{bi('th', str(row.get('label_en', '')), str(row.get('label_zh', '')))}"
        f"<td>{esc(row.get('value', ''))}</td></tr>"
        for row in rows
    )
    return f'<div class="table-wrap"><table>{body}</table></div>' if body else ""


def _inline_file(
    rel: str,
    title_en: str | None = None,
    title_zh: str | None = None,
    max_chars: int = 12000,
) -> str:
    path = REPO_ROOT / rel
    if not path.exists():
        text = "Not present in this local run."
    else:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            text = "Unreadable file."
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... truncated ({len(text)} chars total)"
    label_en = title_en or pathlib.PurePosixPath(rel).name
    label_zh = title_zh or label_en
    source = f'<div class="file-source"><code>{esc(rel)}</code></div>'
    return subsection(label_en, label_zh, f"{source}<pre>{esc(text)}</pre>")


def _local_pipeline_mermaid(data: dict) -> str:
    outputs: dict[str, str] = {}
    for row in (data.get("stages") or {}).get("rows", []):
        outputs[str(row.get("stage_en", ""))] = str(row.get("output", "0")).replace(",", "")
    splits = {str(r.get("split", "")): r for r in (data.get("splits") or {}).get("rows", [])}
    scheme = str(data.get("student_scheme_label") or "Pass@3")
    k_text = scheme.split("@")[-1]
    k = int(k_text) if k_text.isdigit() and int(k_text) >= 2 else 0
    hard_label = f"hard 0/{k}" if k else "hard"
    med_label = f"medium 1-{k - 1}/{k}" if k else "medium"
    easy_label = f"easy {k}/{k}" if k else "easy"

    def _verified_count(split: str) -> str:
        return str(splits.get(split, {}).get("verified", "0")).replace(",", "")

    lines = [
        "flowchart LR",
        '  subgraph OFFLINE ["本地离线数据流水线"]',
        f'    RAW["原始 RTL raw.jsonl ({outputs.get("ingest", "0")})"] --> NORM["规范化 normalize ({outputs.get("normalize", "0")})"]',
        f'    NORM --> DEDUP["去重 deduplicate ({outputs.get("deduplicate", "0")})"]',
        f'    DEDUP --> ANN["规格标注 annotate ({outputs.get("annotate", "0")})"]',
        f'    ANN --> ALIGN["端口对齐 align_ports ({outputs.get("align_ports", "0")})"]',
        f'    ALIGN --> VER["双仿真与门禁 verify ({outputs.get("verify_dual_sim", "0")})"]',
        "  end",
        f'  VER --> SPLIT["切分 split seed 42 (train {_verified_count("train")} / val {_verified_count("val")} / test {_verified_count("test")})"]',
        f'  SPLIT --> GRADE["学生 {scheme} 难度分级"]',
        f'  GRADE -->|"{hard_label}"| SFT["分配 sft"]',
        "  SPLIT --> SFT",
        f'  GRADE -->|"{med_label}"| RL["分配 rl"]',
        f'  GRADE -->|"{easy_label}"| DROP["分配 discard: 舍弃"]',
        '  VER --> VIEW["数据视图 Data view"]',
        "  SFT --> VIEW",
        "  RL --> VIEW",
    ]
    return mermaid_diagram("\n".join(lines))


def _actual_training_body(actual: dict) -> str:
    overview_extra = ""
    if actual.get("artifacts"):
        overview_extra += subsection(
            "Training data views", "训练数据视图", render_table(actual["artifacts"])
        )
    diagnostics = _kv_rows(actual.get("rows", []))
    if actual.get("steps"):
        diagnostics += subsection("Steps", "步指标", render_table(actual["steps"]))
    if not diagnostics:
        diagnostics = render_table(actual["opd_cloud"])
    opd_body = subsection("Cloud", "云端", render_table(actual["opd_cloud"]))
    return "\n".join(
        [
            stage_section("training", 0, kpi_grid(actual["kpis"]) + overview_extra),
            stage_section(
                "training",
                1,
                subsection("SFT", "SFT", render_table(actual["sft"]))
                + subsection("RL", "RL", render_table(actual["rl"])),
            ),
            stage_section("training", 2, diagnostics),
            stage_section(
                "training",
                3,
                subsection(
                    "MOPD / OPD after RL",
                    "MOPD / RL 后可选 OPD",
                    opd_body,
                ),
            ),
        ]
    )


def _docs_body(root: pathlib.Path = REPO_ROOT) -> str:
    sections = load_docs_sections(root, DOC_GROUPS, REPO_URL)
    return section(
        "Project documentation",
        "项目文档",
        docs_browser(DOC_GROUPS, sections, REPO_URL),
    )


def _data_body(tel: dict) -> str:
    data = tel["data"]
    profile = chart_grid(
        [
            histogram_chart(
                chart["title_en"],
                chart["title_zh"],
                chart["bins"],
                chart["color"],
            )
            for chart in data.get("profile_charts", [])
        ]
    )
    return "\n".join(
        [
            stage_section(
                "data",
                0,
                _local_pipeline_mermaid(data)
                + kpi_grid(data["kpis"])
                + subsection(
                    "Stage counts",
                    "阶段计数",
                    funnel_table(data["stages"], "output", "dropped"),
                )
                + subsection("Split counts", "切分计数", render_table(data["splits"])),
            ),
            stage_section("data", 1, profile),
            stage_section(
                "data",
                2,
                subsection(
                    "Mixing ratios and the golden ratio",
                    "配比口径与黄金配比",
                    render_table(data["mixing_concepts"]),
                )
                + subsection(
                    "RL task bucket mix",
                    "RL 跨任务桶配比",
                    render_table(data["task_bucket_mix"]),
                    "Target shares are starting ablation points from dataset-budget.yaml (min 5% per admitted bucket); current columns are measured task counts, not token shares.",
                    "目标值来自 dataset-budget.yaml 的消融起始配比（每个准入桶保 5% 下限）；当前列为实测任务数及占比，规划口径为单 epoch token 占比。",
                )
                + subsection(
                    "SFT source mix",
                    "SFT 来源与形态配比",
                    render_table(data["sft_source_mix"]),
                    "train_set.jsonl currently concatenates plain train rows and local rejection trajectories because teacher_hard/train.jsonl is absent; SFT_DATA_MODE=teacher-hard switches to verified cloud teacher trajectories once generated.",
                    "当前 train_set.jsonl 因缺少 teacher_hard/train.jsonl 回退为本地 plain 训练视图与本地拒绝采样轨迹拼接；生成教师轨迹后由 SFT_DATA_MODE=teacher-hard 切换为云端难题教师轨迹。",
                )
                + subsection(
                    "Student difficulty routing",
                    "学生难度分流明细",
                    render_table(data["student_difficulty"]),
                    "Routing assigns each task to sft, rl or discard; it is an admission rule rather than a token mixing ratio.",
                    "分流决定题目进入 sft、rl 还是 discard 池，是准入规则而非 token 混合比例。",
                ),
            ),
            stage_section("data", 3, dataset_browser(data["dataset_browser"])),
        ]
    )


def _annotation_body(tel: dict) -> str:
    annotation = tel.get("annotation") or tel["data"].get("annotation") or {}
    kpis = annotation.get("kpis", [])
    tasks = annotation.get("tasks")
    parts = [kpi_grid(kpis)]
    if tasks:
        parts.append(render_table(tasks))
    return section(
        "Annotation queue",
        "标注队列",
        "\n".join(parts),
    )


def _model_body(tel: dict) -> str:
    model = tel["model"]
    return "\n".join(
        [
            stage_section(
                "model",
                0,
                kpi_grid(model["kpis"])
                + subsection(
                    "Model and training configs",
                    "模型与训练配置",
                    render_table(model["configs"]),
                ),
            ),
            stage_section(
                "model",
                1,
                "\n".join(
                    [
                        _inline_file(
                            "rtlcodingagent/train/configs/sft.yaml",
                            "sft.yaml",
                            "sft.yaml",
                        ),
                        _inline_file(
                            "rtlcodingagent/train/configs/opd.yaml",
                            "opd.yaml",
                            "opd.yaml",
                        ),
                        _inline_file(
                            "rtlcodingagent/train/configs/bailian_opd.yaml",
                            "bailian_opd.yaml",
                            "bailian_opd.yaml",
                        ),
                    ]
                ),
            ),
            stage_section(
                "model",
                2,
                subsection("Model runs", "模型运行", render_table(model["runs"])),
            ),
            stage_section(
                "model",
                3,
                _inline_file(
                    "artifacts/opd/local/opsd_report.json",
                    "opsd_report.json",
                    "opsd_report.json",
                    max_chars=12000,
                ),
            ),
        ]
    )


def _training_body(tel: dict) -> str:
    return _actual_training_body(tel["training"])


def _inference_body(tel: dict) -> str:
    inference = tel["inference"]
    return "\n".join(
        [
            stage_section(
                "inference",
                0,
                kpi_grid(inference["kpis"])
                + subsection(
                    "Endpoint defaults",
                    "端点默认值",
                    render_table(inference["endpoints"]),
                ),
            ),
            stage_section(
                "inference",
                1,
                subsection(
                    "Serving and rollout",
                    "服务与 rollout",
                    render_table(inference["rollout"]),
                ),
            ),
            stage_section(
                "inference",
                2,
                "\n".join(
                    [
                        _inline_file(
                            "rtlcodingagent/serve/launch_vllm.sh",
                            "launch_vllm.sh",
                            "launch_vllm.sh",
                        ),
                        _inline_file(
                            "rtlcodingagent/serve/launch_teacher.sh",
                            "launch_teacher.sh",
                            "launch_teacher.sh",
                        ),
                    ]
                ),
            ),
            stage_section(
                "inference",
                3,
                "\n".join(
                    [
                        _inline_file(
                            "rtlcodingagent/serve/benchmark_throughput.py",
                            "benchmark_throughput.py",
                            "benchmark_throughput.py",
                        ),
                        _inline_file(
                            "artifacts/smoke/smoke-report.json",
                            "smoke-report.json",
                            "smoke-report.json",
                        ),
                    ]
                ),
            ),
        ]
    )


def _harness_body(tel: dict, trace: dict) -> str:
    harness = tel["harness"]
    final_rtl = str(trace.get("final_rtl", ""))
    final_rtl_block = (
        '<div class="actions">'
        + button("show / hide final RTL", "展开 / 收起最终 RTL", 'data-toggle="final-rtl"')
        + button("copy final RTL", "复制最终 RTL", 'data-copy-target="final-rtl"')
        + f'</div><pre id="final-rtl">{esc(final_rtl)}</pre>'
    )
    return "\n".join(
        [
            stage_section(
                "harness",
                0,
                kpi_grid(harness["kpis"]),
            ),
            stage_section(
                "harness",
                1,
                subsection("Episode turns", "Episode 轮次", render_table(harness["turns"]))
                + subsection("Tool schemas", "工具 schema", render_table(harness["tools"])),
            ),
            stage_section(
                "harness",
                2,
                subsection("Harness registry", "Harness 注册表", render_table(harness["harnesses"]))
                + "\n".join(
                    [
                        _inline_file(
                            "rtlcodingagent/harness/harness_registry.py",
                            "harness_registry.py",
                            "harness_registry.py",
                        ),
                        _inline_file(
                            "rtlcodingagent/harness/tool_call_schema.py",
                            "tool_call_schema.py",
                            "tool_call_schema.py",
                        ),
                    ]
                ),
            ),
            stage_section(
                "harness",
                3,
                subsection("Final RTL", "最终 RTL", final_rtl_block)
                + "\n".join(
                    [
                        _inline_file(
                            "artifacts/smoke/episode-trace.json",
                            "episode-trace.json",
                            "episode-trace.json",
                        ),
                        _inline_file(
                            "artifacts/smoke/smoke-report.json",
                            "smoke-report.json",
                            "smoke-report.json",
                        ),
                    ]
                ),
            ),
        ]
    )


def _eval_body(tel: dict) -> str:
    evaluation = tel["eval"]
    return "\n".join(
        [
            stage_section(
                "eval",
                0,
                kpi_grid(evaluation["kpis"]),
            ),
            stage_section(
                "eval",
                1,
                subsection("Baseline suites", "基线套件", render_table(evaluation["suites"])),
            ),
            stage_section(
                "eval",
                2,
                subsection(
                    "Frozen internal benchmark",
                    "冻结内部基准",
                    render_table(evaluation["internal"]),
                ),
            ),
            stage_section(
                "eval",
                3,
                "\n".join(
                    [
                        _inline_file(
                            "artifacts/smoke/smoke-report.json",
                            "smoke-report.json",
                            "smoke-report.json",
                        ),
                        _inline_file(
                            "artifacts/smoke/stage_runs/eval/baseline.json",
                            "baseline.json",
                            "baseline.json",
                        ),
                        _inline_file(
                            "artifacts/benchmarks/internal/manifest.json",
                            "manifest.json",
                            "manifest.json",
                        ),
                    ]
                ),
            ),
        ]
    )


def _safety_body(tel: dict) -> str:
    safety = tel["safety"]
    return "\n".join(
        [
            stage_section(
                "safety",
                0,
                kpi_grid(safety["kpis"]),
            ),
            stage_section(
                "safety",
                1,
                subsection("Probe values", "探针值", render_table(safety["checks"])),
            ),
            stage_section(
                "safety",
                2,
                subsection("Contamination policy", "污染策略", render_table(safety["policy"])),
            ),
            stage_section(
                "safety",
                3,
                "\n".join(
                    [
                        _inline_file(
                            "artifacts/smoke/smoke-report.json",
                            "smoke-report.json",
                            "smoke-report.json",
                        ),
                        _inline_file(
                            "artifacts/benchmarks/internal/manifest.json",
                            "manifest.json",
                            "manifest.json",
                        ),
                    ]
                ),
            ),
        ]
    )


def _ops_body(tel: dict) -> str:
    ops = tel["ops"]
    return "\n".join(
        [
            stage_section(
                "ops",
                0,
                kpi_grid(ops["kpis"])
                + subsection(
                    "Feedback and augmentation",
                    "反馈与增强",
                    render_table(ops["feedback"]),
                ),
            ),
            stage_section(
                "ops",
                1,
                subsection("Stage timings", "阶段耗时", render_table(ops["timings"]))
                + subsection("Trace spans", "Trace span", render_table(ops["traces"])),
            ),
            stage_section(
                "ops",
                2,
                subsection("Telemetry services", "遥测服务", render_table(ops["services"]))
                + subsection("Alert rules", "告警规则", render_table(ops["alerts"])),
            ),
            stage_section(
                "ops",
                3,
                "\n".join(
                    [
                        _inline_file(
                            "artifacts/smoke/smoke-report.json",
                            "smoke-report.json",
                            "smoke-report.json",
                        ),
                        _inline_file(
                            "artifacts/smoke/scale-telemetry.json",
                            "scale-telemetry.json",
                            "scale-telemetry.json",
                        ),
                        _inline_file(
                            "artifacts/smoke/stage_runs/ops/user-feedback.jsonl",
                            "user-feedback.jsonl",
                            "user-feedback.jsonl",
                        ),
                        _inline_file(
                            "rtlcodingagent/telemetry/grafana/rtlcodingagent.json",
                            "rtlcodingagent.json (Grafana)",
                            "rtlcodingagent.json (Grafana)",
                        ),
                        _inline_file(
                            "rtlcodingagent/telemetry/prometheus.yml",
                            "prometheus.yml",
                            "prometheus.yml",
                        ),
                        _inline_file(
                            "rtlcodingagent/telemetry/alerts.yml",
                            "alerts.yml",
                            "alerts.yml",
                        ),
                        _inline_file(
                            "rtlcodingagent/telemetry/compose.yml",
                            "compose.yml",
                            "compose.yml",
                        ),
                    ]
                ),
            ),
            action_bar(
                [
                    button(
                        "copy golden-tier command",
                        "复制 golden 档命令",
                        'data-copy="make smoke"',
                    ),
                ]
            ),
        ]
    )


def _feedback_body(tel: dict) -> str:
    feedback_extra = (
        '<div class="feedback-field">'
        f'<label for="fb-task">{bi("span", "Task ID (optional)", "任务编号（可选）")}</label>'
        '<input id="fb-task" name="task_id" maxlength="160" '
        'data-en-placeholder="smoke-counter8" data-zh-placeholder="smoke-counter8"></div>'
        '<div class="feedback-field">'
        f'<label for="fb-gate">{bi("span", "Gate (optional)", "门禁（可选）")}</label>'
        '<input id="fb-gate" name="gate" maxlength="160" '
        'data-en-placeholder="compile / sim / ppa" data-zh-placeholder="compile / sim / ppa"></div>'
        '<div class="feedback-field">'
        f'<label for="fb-flow">{bi("span", "Flow (optional)", "流程（可选）")}</label>'
        '<input id="fb-flow" name="flow" maxlength="160" '
        'data-en-placeholder="data -> model -> training" data-zh-placeholder="data -> model -> training"></div>'
        '<div class="feedback-field">'
        f'<label for="fb-trace">{bi("span", "Trace reference (optional)", "trace 引用（可选）")}</label>'
        '<input id="fb-trace" name="trace_ref" maxlength="240" '
        'data-en-placeholder="trace-4821" data-zh-placeholder="trace-4821"></div>'
    )
    parts = []
    feedback_table = (tel.get("ops") or {}).get("feedback")
    if feedback_table and feedback_table.get("rows"):
        parts.append(
            section(
                "Verified feedback",
                "已验证反馈",
                render_table(feedback_table),
            )
        )
    parts.extend(
        [
            section(
                "Feedback submission",
                "反馈提交",
                feedback_form(
                    "http://127.0.0.1:8787/feedback",
                    extra_fields=feedback_extra,
                    queue_key="rtl-feedback-queue",
                    include_audio_note=False,
                ),
            ),
            action_bar(
                [
                    button(
                        "copy feedback collector command",
                        "复制反馈采集命令",
                        'data-copy="python -m rtlcodingagent.harness.user_feedback_collector serve --store artifacts/smoke/user-feedback.jsonl --port 8787"',
                    ),
                    button(
                        "copy feedback export command",
                        "复制反馈导出命令",
                        'data-copy="python -m rtlcodingagent.harness.user_feedback_collector export --store artifacts/smoke/user-feedback.jsonl --out artifacts/smoke/feedback-augmentation.jsonl"',
                    ),
                ]
            ),
        ]
    )
    return "\n".join(parts)


def _people_body() -> str:
    return personnel_management(STAGE_NAMES)


def _smoke_run_button(key: str, command: str) -> str:
    return button(
        "Test",
        "测试",
        f'data-copy="{esc(command)}" data-test-run="{esc(key)}"',
    )


def _test_body() -> str:
    rows = []
    for key in TASK_STAGE_KEYS:
        _, _, command = STAGE_TEST_COMMANDS[key]
        desc_en, desc_zh = STAGE_TEST_DESCRIPTIONS[key]
        label_en, label_zh = STAGE_NAMES[key]
        rows.append(
            [
                bi("span", label_en, label_zh),
                bi("span", desc_en, desc_zh),
                _smoke_run_button(key, command),
                button("View", "查看", f'data-stage-jump="{esc(key)}"'),
            ]
        )
    return section(
        "Unit tests",
        "单元测试",
        data_table(
            [
                ("Stage", "阶段"),
                ("Description", "说明"),
                ("Test", "测试"),
                ("Result", "结果"),
            ],
            rows,
        ),
    )


def render_smoke_dashboard(
    report: dict,
    trace: dict,
    telemetry: dict | None = None,
    docs_root: pathlib.Path | None = None,
    task_key: str | None = None,
) -> str:
    tel = telemetry if telemetry is not None else build_actual_dashboard_telemetry()
    ref_tel = build_dashboard_telemetry()
    default_task = task_key if task_key in (EXAMPLE_TASK_KEY, TEST_TASK_KEY) else EXAMPLE_TASK_KEY
    test_bodies = {
        "data": _data_body(tel),
        "model": _model_body(tel),
        "training": _training_body(tel),
        "inference": _inference_body(tel),
        "harness": _harness_body(tel, trace),
        "eval": _eval_body(tel),
        "safety": _safety_body(tel),
        "ops": _ops_body(tel),
    }
    example_bodies = {
        "data": ref_views._data_body(ref_tel),
        "model": ref_views._model_body(ref_tel),
        "training": ref_views._training_body(ref_tel),
        "inference": ref_views._inference_body(ref_tel),
        "harness": ref_views._harness_body(ref_tel),
        "eval": ref_views._eval_body(ref_tel),
        "safety": ref_views._safety_body(ref_tel),
        "ops": ref_views._ops_body(ref_tel),
    }
    bodies = {
        **test_bodies,
        "annotation": _annotation_body(tel),
        "feedback": _feedback_body(tel),
        "people": _people_body(),
        "docs": _docs_body(docs_root or REPO_ROOT),
        "test": _test_body(),
    }
    sections = []
    for key in STAGE_ORDER:
        body = bodies[key]
        if key in TASK_STAGE_KEYS:
            body = task_panel(
                EXAMPLE_TASK_KEY,
                example_bodies[key],
                active=default_task == EXAMPLE_TASK_KEY,
            ) + "\n" + task_panel(
                TEST_TASK_KEY,
                test_bodies[key],
                active=default_task == TEST_TASK_KEY,
            )
        sections.append(stage_panel(key, body, active=key == STAGE_ORDER[0]))
    header = dashboard_header(
        "💻 RTL Coding Agent",
        "💻 RTL Coding Agent",
        theme_switcher()
        + language_switcher()
        + task_switcher(
            [
                (EXAMPLE_TASK_KEY, "example", "example"),
                (TEST_TASK_KEY, "test", "test"),
            ],
            active=default_task,
        )
        + account_switcher(),
        github_url=REPO_URL,
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>💻 RTL Coding Agent</title>
<style>{STYLE}</style>
</head>
<body>
{header}
{signed_out_notice()}
{no_access_notice()}
{stage_tabs(STAGE_ORDER, STAGE_NAMES)}
{chr(10).join(sections)}
{row_detail_dialog()}
{account_dialog()}
{dashboard_config("rtl-dashboard-session")}
<script>{SCRIPT}</script>
</body>
</html>
"""


def write_smoke_dashboard(out_dir: pathlib.Path) -> pathlib.Path:
    """Write `dashboard.html` and `scale-telemetry.json`; return dashboard path."""
    report_path = out_dir / "smoke-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    trace = json.loads((out_dir / "episode-trace.json").read_text(encoding="utf-8"))
    telemetry = build_actual_dashboard_telemetry()
    out_path = out_dir / "dashboard.html"
    out_path.write_text(
        render_smoke_dashboard(
            report,
            trace,
            telemetry=telemetry,
            docs_root=REPO_ROOT,
            task_key=TEST_TASK_KEY,
        ),
        encoding="utf-8",
    )
    (out_dir / "scale-telemetry.json").write_text(
        json.dumps(telemetry, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def write_site_dashboard(
    site_dir: pathlib.Path | None = None,
    smoke_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Publish the dashboard as the project homepage while preserving the old page as docs.html."""
    root = pathlib.Path(__file__).resolve().parents[2]
    site = pathlib.Path(site_dir) if site_dir is not None else root / "site"
    smoke = pathlib.Path(smoke_dir) if smoke_dir is not None else root / "artifacts" / "smoke"
    site.mkdir(parents=True, exist_ok=True)
    index_path = site / "index.html"
    docs_path = site / "docs.html"
    if not docs_path.exists() and index_path.exists():
        docs_path.write_text(index_path.read_text(encoding="utf-8"), encoding="utf-8")
    report_path = smoke / "smoke-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    trace = json.loads((smoke / "episode-trace.json").read_text(encoding="utf-8"))
    telemetry = build_actual_dashboard_telemetry()
    html = render_smoke_dashboard(
        report,
        trace,
        telemetry=telemetry,
        docs_root=root,
        task_key=EXAMPLE_TASK_KEY,
    )
    (site / "dashboard.html").write_text(html, encoding="utf-8")
    index_path.write_text(html, encoding="utf-8")
    return index_path
