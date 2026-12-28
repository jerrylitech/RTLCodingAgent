"""Reference-scale stage views for the industrial-scale example task.

Renders the eight lifecycle stages from the deterministic reference-scale
telemetry snapshot in ``dashboard_telemetry`` (60,000-episode budget window).
Section headings come from ``stage_sections`` so the sidebar matches ``test``.
"""

from __future__ import annotations

import json

from .dashboard_visual_components import (
    action_bar,
    button,
    chart_grid,
    dataset_browser,
    esc,
    funnel_table,
    histogram_chart,
    kpi_grid,
    kv_table,
    line_chart,
    link,
    render_table,
    scalar_grid,
    subsection,
)
from .stage_sections import mermaid_diagram, stage_section

REF_DATA_MERMAID = """flowchart LR
  subgraph REF ["Reference-scale offline pipeline (60k episode budget)"]
    RAW["Multi-source RTL corpus"] --> NORM["Normalize and deduplicate"]
    NORM --> ANN["Spec and testbench annotation"]
    ANN --> VER["Dual-sim and mutation gates"]
  end
  VER --> SPLIT["Leakage-free split"]
  SPLIT --> ALLOC["Curriculum allocation: sft, rl, discard"]
  ALLOC --> SFT["SFT training view"]
  ALLOC --> RL["RL task pool"]
  ALLOC --> BENCH["Frozen benchmark (never trained)"]
  VER --> VIEW["Data view"]"""


def doc_link(label_en: str, label_zh: str, doc: str) -> str:
    base = "https://github.com/jerrylitech/RTLCodingAgent/blob/main/docs"
    en_href = f"{base}/{doc}.md"
    zh_href = f"{base}/{doc}.zh.md"
    return link(
        label_en,
        label_zh,
        en_href,
        f'data-en-href="{esc(en_href)}" data-zh-href="{esc(zh_href)}"',
    )


def _tool_call_row(call: dict) -> str:
    files = ", ".join(str(name) for name in call.get("files", []))
    return (
        f"<tr><td>{esc(call.get('tool', ''))}</td>"
        f"<td>{esc(call.get('top', ''))}</td>"
        f"<td>{esc(call.get('simulator', ''))}</td>"
        f"<td>{esc(files)}</td></tr>"
    )


def _turn_row(step: int, turn: dict) -> str:
    call = turn.get("call", {})
    arguments = json.dumps(call.get("arguments", {}), ensure_ascii=False)
    returned = turn.get("return", {})
    return (
        f"<tr><td>{step}</td>"
        f"<td>{esc(call.get('name', ''))}</td>"
        f"<td><code>{esc(arguments)}</code></td>"
        f"<td>{esc(returned.get('status', ''))}</td></tr>"
    )


def _data_body(tel: dict) -> str:
    data = tel["data"]
    subsets = render_table(data["subsets"])
    funnel = funnel_table(data["funnel"], "kept_rows", "dropped")
    mixing = render_table(data["mix_rows"])
    profile = chart_grid(
        [
            histogram_chart(
                chart["title_en"],
                chart["title_zh"],
                chart["bins"],
                chart["color"],
            )
            for chart in data["profile_charts"]
        ]
    )
    browser = dataset_browser(data["dataset_browser"])
    return "\n".join(
        [
            stage_section(
                "data",
                0,
                mermaid_diagram(REF_DATA_MERMAID)
                + kpi_grid(data["kpis"])
                + subsection(
                    "Dataset funnel",
                    "数据漏斗",
                    funnel,
                    str(data.get("funnel_note_en", "")),
                    str(data.get("funnel_note_zh", "")),
                )
                + subsection(
                    "Subsets",
                    "子集",
                    subsets,
                    str(data.get("corpus_note_en", "")),
                    str(data.get("corpus_note_zh", "")),
                ),
            ),
            stage_section(
                "data",
                1,
                profile,
                str(data.get("profile_note_en", "")),
                str(data.get("profile_note_zh", "")),
            ),
            stage_section(
                "data",
                2,
                subsection(
                    "What mixing ratios mean",
                    "配比口径与任务桶定义",
                    kv_table(
                        [
                            {
                                "label_en": "Ratio unit",
                                "label_zh": "配比口径",
                                "value": "Single-epoch token share (sample counts are secondary); easy/medium/hard routing is separate",
                            },
                            {
                                "label_en": "DE (design)",
                                "label_zh": "DE（设计）",
                                "value": "rtl-gen (spec → RTL) | rtl-repair (bug report + RTL → patch)",
                            },
                            {
                                "label_en": "DV (verification)",
                                "label_zh": "DV（验证）",
                                "value": "tb-gen (RTL → cocotb/UVM TB) | cov-close (coverage gap → directed test)",
                            },
                            {
                                "label_en": "SYN+STA (synthesis & timing)",
                                "label_zh": "SYN+STA（综合与时序）",
                                "value": "syn-recipe (constraints → synthesis script) | sta-fix (violation → ECO)",
                            },
                            {
                                "label_en": "other",
                                "label_zh": "other（其余桶）",
                                "value": "ip-integ and other admitted tasks; DFT/PD/K-lib are roadmap and not in the training mix",
                            },
                            {
                                "label_en": "Golden ratio",
                                "label_zh": "黄金配比",
                                "value": "No universal golden ratio: DE 60% / DV 20% / SYN+STA 15% / other 5% and SFT form shares are ablation starting points",
                            },
                        ]
                    ),
                )
                + subsection("Mixing ratios & gates", "数据配比与门禁", mixing),
            ),
            stage_section(
                "data",
                3,
                browser,
                str(data.get("browser_note_en", "")),
                str(data.get("browser_note_zh", "")),
            ),
            action_bar(
                [
                    link(
                        "open task",
                        "打开 task",
                        "../../data/smoke/counter8/task.json",
                    ),
                    link(
                        "open golden patch",
                        "打开 golden patch",
                        "../../data/smoke/counter8/golden_counter8.v",
                    ),
                    link(
                        "open recorded results",
                        "打开 recorded results",
                        "../../data/smoke/counter8/recorded_tool_results.json",
                    ),
                    link(
                        "open reference telemetry",
                        "打开参考遥测",
                        "scale-telemetry.json",
                    ),
                    doc_link(
                        "open dataset budget doc",
                        "打开数据预算文档",
                        "dataset-budget",
                    ),
                    doc_link(
                        "open scale and units doc",
                        "打开规模与单位文档",
                        "scale-and-units",
                    ),
                ]
            ),
        ]
    )


def _model_body(tel: dict) -> str:
    model = tel["model"]
    models = render_table(model["models"])
    architecture = render_table(model["architecture_rows"])
    ablation = render_table(model["ablation_rows"])
    checkpoints = render_table(model["checkpoint_rows"])
    management = render_table(model["model_management"])
    return "\n".join(
        [
            stage_section(
                "model",
                0,
                kpi_grid(model["kpis"]) + subsection("Models", "模型列表", models),
            ),
            stage_section(
                "model",
                1,
                subsection("Architecture", "架构对比", architecture),
            ),
            stage_section(
                "model",
                2,
                subsection("Ablations", "消融实验", ablation),
            ),
            stage_section(
                "model",
                3,
                subsection("Checkpoint registry", "检查点管理", checkpoints)
                + subsection("Model management", "模型管理", management),
            ),
            action_bar(
                [
                    link(
                        "open profile",
                        "打开 profile",
                        "../../data/smoke/smoke_profile.yaml",
                    ),
                    button(
                        "copy model-tier command",
                        "复制模型档命令",
                        'data-copy="SMOKE_WITH_MODEL=1 make smoke"',
                    ),
                    doc_link(
                        "open model selection doc",
                        "打开模型选型文档",
                        "model-selection",
                    ),
                ]
            ),
        ]
    )


def _training_body(tel: dict) -> str:
    training = tel["training"]
    groups = []
    for group in training["scalar_groups"]:
        groups.append(
            subsection(
                group["title_en"],
                group["title_zh"],
                scalar_grid(group["scalars"]),
            )
        )
    checkpoints = render_table(training["checkpoints"])
    diagnostics = render_table(training["diagnostic_rows"])
    return "\n".join(
        [
            stage_section(
                "training",
                0,
                kpi_grid(training["kpis"])
                + subsection("Run config", "训练配置", kv_table(training["run_rows"])),
            ),
            stage_section("training", 1, "\n".join(groups)),
            stage_section(
                "training",
                2,
                subsection("Reward diagnostics", "奖励诊断", diagnostics),
            ),
            stage_section(
                "training",
                3,
                subsection("RL checkpoints", "RL 检查点", checkpoints),
            ),
            action_bar(
                [
                    button(
                        "copy tensorboard command",
                        "复制 TensorBoard 命令",
                        'data-copy="tensorboard --logdir artifacts/train --port 6006"',
                    ),
                    doc_link(
                        "open training doc",
                        "打开训练文档",
                        "training-objectives",
                    ),
                    doc_link(
                        "open distributed doc",
                        "打开分布式文档",
                        "distributed",
                    ),
                ]
            ),
        ]
    )


def _inference_body(tel: dict) -> str:
    inference = tel["inference"]
    histograms = (
        '<div class="chart-grid">\n'
        + "\n".join(
            histogram_chart(
                item["title_en"],
                item["title_zh"],
                item["bins"],
                str(item.get("color", "#0969da")),
            )
            for item in inference["histograms"]
        )
        + "\n</div>"
    )
    charts = (
        '<div class="chart-grid">\n'
        + "\n".join(
            line_chart(
                item["title_en"],
                item["title_zh"],
                item["series"],
                unit=str(item.get("unit", "")),
            )
            for item in inference["charts"]
        )
        + "\n</div>"
    )
    routing = render_table(inference["routing_rows"])
    toolchain = render_table(inference["toolchain_rows"])
    return "\n".join(
        [
            stage_section(
                "inference",
                0,
                kpi_grid(inference["kpis"]),
            ),
            stage_section(
                "inference",
                1,
                subsection("Latency percentiles", "延迟分位", render_table(inference["latency_rows"]))
                + subsection("Latency distributions", "延迟分布", histograms)
                + subsection("24h trends", "24 小时趋势", charts),
            ),
            stage_section(
                "inference",
                2,
                subsection("Serving pools", "服务池", routing),
            ),
            stage_section(
                "inference",
                3,
                subsection("Toolchain & licenses", "工具链与许可", toolchain),
            ),
            action_bar(
                [
                    doc_link(
                        "open distributed doc",
                        "打开分布式文档",
                        "distributed",
                    ),
                    doc_link(
                        "open model selection doc",
                        "打开模型选型文档",
                        "model-selection",
                    ),
                    link(
                        "open reference telemetry",
                        "打开参考遥测",
                        "scale-telemetry.json",
                    ),
                ]
            ),
        ]
    )


def _harness_body(tel: dict) -> str:
    harness = tel["harness"]
    memory = harness["memory"]
    tool_calls = harness["tool_calls"]
    mcp = harness["mcp"]
    skills = harness["skills"]
    buckets = render_table(harness["bucket_rows"])
    tools = render_table(harness["tool_rows"])
    bad_cases = render_table(harness["bad_case_rows"])
    static_memory = subsection(
        "Static memory",
        "静态记忆",
        kpi_grid(memory["knowledge_base"]["kpis"])
        + render_table(memory["knowledge_base"]["spec_rows"])
        + render_table(memory["knowledge_base"]["checklist_rows"]),
    )
    dynamic_memory = subsection(
        "Dynamic memory",
        "动态记忆",
        kpi_grid(memory["kpis"]) + render_table(memory["layer_rows"]),
    )
    trace_body = bad_cases
    if harness.get("trajectory_rows"):
        trace_body += subsection(
            "Trajectory summary",
            "轨迹汇总",
            kv_table(
                [
                    {"label_en": label_en, "label_zh": label_zh, "value": value}
                    for label_en, label_zh, value in harness["trajectory_rows"]
                ]
            ),
        )
    return "\n".join(
        [
            stage_section(
                "harness",
                0,
                kpi_grid(harness["kpis"]) + buckets,
            ),
            stage_section(
                "harness",
                1,
                subsection(
                    "Tool calls",
                    "工具调用",
                    kpi_grid(tool_calls["kpis"])
                    + tools
                    + render_table(tool_calls["contract_rows"]),
                ),
            ),
            stage_section(
                "harness",
                2,
                static_memory
                + dynamic_memory
                + subsection(
                    "MCP servers and policy",
                    "MCP 服务与策略",
                    kpi_grid(mcp["kpis"])
                    + render_table(mcp["servers"])
                    + render_table(mcp["policy_rows"]),
                )
                + subsection(
                    "Skill catalog",
                    "Skill 目录",
                    kpi_grid(skills["kpis"]) + render_table(skills["skill_rows"]),
                    skills["note_en"],
                    skills["note_zh"],
                ),
            ),
            stage_section(
                "harness",
                3,
                trace_body,
            ),
            action_bar(
                [
                    doc_link(
                        "open eval signoff doc",
                        "打开评测签收文档",
                        "eval-signoff",
                    ),
                    doc_link(
                        "open smoke test doc",
                        "打开 smoke 测试文档",
                        "smoke-test",
                    ),
                ]
            ),
        ]
    )


def _eval_body(tel: dict) -> str:
    evaluation = tel["eval"]
    suites = render_table(evaluation["suites"])
    gates = render_table(evaluation["gates"])
    coverage = render_table(evaluation["coverage"])
    ppa = render_table(evaluation["ppa"])
    discipline = render_table(evaluation["discipline_rows"])
    charts = (
        '<div class="chart-grid">\n'
        + "\n".join(
            line_chart(
                item["title_en"],
                item["title_zh"],
                item["series"],
                unit=str(item.get("unit", "")),
            )
            for item in evaluation["charts"]
        )
        + "\n</div>"
    )
    return "\n".join(
        [
            stage_section(
                "eval",
                0,
                kpi_grid(evaluation["kpis"]) + charts,
            ),
            stage_section("eval", 1, suites),
            stage_section(
                "eval",
                2,
                subsection("Reward ladder gates", "奖励阶梯门", gates)
                + subsection("Signoff coverage", "签收覆盖", coverage)
                + subsection("PPA envelope", "PPA 包络", ppa),
            ),
            stage_section(
                "eval",
                3,
                subsection(
                    "Automated failure analysis",
                    "自动失败分析",
                    kpi_grid(evaluation["failure_kpis"])
                    + render_table(evaluation["failure_rows"]),
                )
                + subsection(
                    "Failure detector quality",
                    "失败检测器质量",
                    render_table(evaluation["detector_rows"]),
                )
                + subsection("Eval hygiene", "评测规范", discipline),
            ),
            action_bar(
                [
                    doc_link(
                        "open eval signoff doc",
                        "打开评测签收文档",
                        "eval-signoff",
                    ),
                    link(
                        "open smoke report",
                        "打开 smoke report",
                        "smoke-report.json",
                    ),
                ]
            ),
        ]
    )


def _safety_body(tel: dict) -> str:
    safety = tel["safety"]
    gates = render_table(safety["gates"])
    redteam = render_table(safety["redteam_rows"])
    notes = kv_table(safety["notes"], ("Policy", "策略"))
    return "\n".join(
        [
            stage_section(
                "safety",
                0,
                kpi_grid(safety["kpis"]) + gates,
            ),
            stage_section(
                "safety",
                1,
                subsection("Red-team suite", "红队套件", redteam),
            ),
            stage_section(
                "safety",
                2,
                subsection("Compliance & sandbox", "合规与沙盒", notes),
            ),
            stage_section(
                "safety",
                3,
                subsection(
                    "Safety policy documents",
                    "安全策略文档",
                    action_bar(
                        [
                            doc_link(
                                "open safety playbook",
                                "打开安全手册",
                                "safety-playbook",
                            ),
                            doc_link(
                                "open ops runbook",
                                "打开运维手册",
                                "ops-runbook",
                            ),
                        ]
                    ),
                ),
            ),
        ]
    )


def _ops_body(tel: dict) -> str:
    ops = tel["ops"]
    slos = render_table(ops["slos"])
    alerts = render_table(ops["alerts"])
    flywheel = render_table(ops["flywheel_rows"])
    services = render_table(ops["services"])
    resources = render_table(ops["resources"])
    charts = (
        '<div class="chart-grid">\n'
        + "\n".join(
            line_chart(
                item["title_en"],
                item["title_zh"],
                item["series"],
                unit=str(item.get("unit", "")),
            )
            for item in ops["charts"]
        )
        + "\n</div>"
    )
    retention = render_table(ops["retention"])
    rollback = kv_table(ops["rollback"], ("State", "状态"))
    feedback = render_table(ops["feedback_rows"])
    return "\n".join(
        [
            stage_section(
                "ops",
                0,
                kpi_grid(ops["kpis"]) + slos,
            ),
            stage_section(
                "ops",
                1,
                subsection("24h ops trends", "24 小时趋势", charts)
                + subsection("Resource utilization", "资源利用率", resources),
            ),
            stage_section(
                "ops",
                2,
                subsection("Service health", "服务健康", services)
                + subsection("Alerts", "告警状态", alerts),
            ),
            stage_section(
                "ops",
                3,
                subsection("Flywheel & release", "飞轮与发布", flywheel)
                + subsection("Feedback dashboard", "反馈看板", feedback)
                + subsection(
                    "Cluster placement and Docker/Kubernetes allocation",
                    "集群与容器分配",
                    render_table(ops["cluster_rows"]),
                )
                + subsection("Retention & rollback", "保留与回滚", retention + rollback),
            ),
            action_bar(
                [
                    link(
                        "open smoke report",
                        "打开 smoke report",
                        "smoke-report.json",
                    ),
                    link(
                        "open reference telemetry",
                        "打开参考遥测",
                        "scale-telemetry.json",
                    ),
                    link(
                        "open Grafana dashboard",
                        "打开 Grafana 仪表板",
                        "../../rtlcodingagent/telemetry/grafana/rtlcodingagent.json",
                    ),
                    link(
                        "open Prometheus config",
                        "打开 Prometheus 配置",
                        "../../rtlcodingagent/telemetry/prometheus.yml",
                    ),
                    link(
                        "open alert rules",
                        "打开告警规则",
                        "../../rtlcodingagent/telemetry/alerts.yml",
                    ),
                    button(
                        "copy golden-tier command",
                        "复制 golden 档命令",
                        'data-copy="make smoke"',
                    ),
                    button(
                        "copy model-tier command",
                        "复制模型档命令",
                        'data-copy="SMOKE_WITH_MODEL=1 make smoke"',
                    ),
                    button(
                        "copy metrics scrape command",
                        "复制指标抓取命令",
                        'data-copy="curl -fsS http://127.0.0.1:9100/metrics | head -n 40"',
                    ),
                    button(
                        "copy PromQL check command",
                        "复制 PromQL 检查命令",
                        'data-copy="promtool check config rtlcodingagent/telemetry/prometheus.yml"',
                    ),
                    doc_link("open ops runbook", "打开运维手册", "ops-runbook"),
                ]
            ),
        ]
    )
