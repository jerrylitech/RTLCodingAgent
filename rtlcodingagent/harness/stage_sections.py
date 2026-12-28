"""Canonical section headings shared by reference and actual stage views.

Keeping the ordered ``h2`` headings identical across tasks guarantees that the
client-side section jump sidebar renders the same subsections for every task.
"""

from __future__ import annotations

from .dashboard_visual_components import esc, section

STAGE_SECTION_TITLES: dict[str, tuple[tuple[str, str], ...]] = {
    "data": (
        ("Data pipeline", "数据流程"),
        ("Dataset distributions", "数据分布"),
        ("Data mixing", "数据配比"),
        ("Data view", "数据视图"),
    ),
    "model": (
        ("Model overview", "模型概览"),
        ("Architecture and configs", "架构与配置"),
        ("Runs and ablations", "运行与消融"),
        ("Checkpoints and management", "检查点与模型管理"),
    ),
    "training": (
        ("Training overview", "训练概览"),
        ("SFT and RL stages", "SFT 与 RL 阶段"),
        ("Reward and diagnostics", "奖励与诊断"),
        ("MOPD and checkpoints", "MOPD 与检查点"),
    ),
    "inference": (
        ("Serving overview", "推理概览"),
        ("Latency and rollout", "延迟与 rollout"),
        ("Serving pools and configs", "服务池与配置"),
        ("Toolchain and artifacts", "工具链与产物"),
    ),
    "harness": (
        ("Harness overview", "Harness 概览"),
        ("Tools and turns", "工具与轮次"),
        ("Registry, memory and MCP", "注册表、记忆与 MCP"),
        ("Final RTL and traces", "最终 RTL 与轨迹"),
    ),
    "eval": (
        ("Eval summary", "评测摘要"),
        ("Benchmark suites", "基准套件"),
        ("Benchmark gates and coverage", "基准门禁与覆盖"),
        ("Eval hygiene and artifacts", "评测规范与产物"),
    ),
    "safety": (
        ("Safety checks", "安全检查"),
        ("Probe values and red-team", "探针值与红队"),
        ("Contamination and sandbox policy", "污染与沙箱策略"),
        ("Safety artifacts", "安全产物"),
    ),
    "ops": (
        ("Ops overview", "运维概览"),
        ("Stage timings and trends", "阶段耗时与趋势"),
        ("Services and alerts", "服务与告警"),
        ("Ops artifacts and configs", "运维产物与配置"),
    ),
}


def stage_section(
    stage_key: str,
    index: int,
    body: str,
    note_en: str = "",
    note_zh: str = "",
) -> str:
    title_en, title_zh = STAGE_SECTION_TITLES[stage_key][index]
    return section(title_en, title_zh, body, note_en, note_zh)


def mermaid_diagram(source: str) -> str:
    return (
        '<div class="mermaid-diagram" data-mermaid>'
        '<pre class="mermaid-source" hidden><code class="language-mermaid">'
        f"{esc(source)}"
        "</code></pre></div>"
    )
