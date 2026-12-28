# 💻 RTL Coding Agent

[![CI](https://github.com/jerrylitech/RTLCodingAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/jerrylitech/RTLCodingAgent/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

[English](README.md) | 中文

**[Coding Agent](https://github.com/jerrylitech/CodingAgent) 的派生子项目：面向 RTL（Verilog / SystemVerilog）代码模型的开放八阶段生命周期。**

RTL Coding Agent 把开放 RTL 语料变成经过验证的代码模型。生命周期每一阶段都在本仓库提供脚本、
配置、双语设计文档与验收条件，运维以 telemetry 为本。

数据 -> 模型 -> 训练 -> 推理 -> Harness -> 评测 -> 安全 -> 运维

默认课程与模型栈：
- 学生 `Qwen/Qwen3.5-9B` 按 Pass@8 做难度分级（每题 8 次采样，`temperature=0.8`、`top_p=0.8`）：中等题（通过率 `0.25-0.75`，即 8 次对 2-6 次）进 RL，难题（`<0.25`，对 0-1 次）用百炼云端教师（`qwen4-max`，备选 `qwen3.7-plus`，读 `DASHSCOPE_API_KEY`）生成教师轨迹做 SFT，易题（`>0.75`）直接舍弃；所有教师都解不出的题丢弃。本地 test 保持 Pass@2（`make grade-difficulty-local`：2 易、1 中、0 难）。难度只认学生 rollout（`artifacts/difficulty/task_grades.json`）；历史 Pass@2 数字（`trajectory_stats.json` 中的 `22/26`）是教师模型的测算结果，绝不算学生难度。在起学生服务并跑分级之前，`Student Pass@k` 显示 `0 / 16`，中等题 RL 池与难题教师 SFT 池均为 0 行。百炼 key 填在仓库根目录 `.env` 的 `DASHSCOPE_API_KEY=`（`make` 与直接 `python -m` 都会读取）。
- 独立示例任务 `data/examples/example/task.json`（`id: "example"`、模块 `example_rr4`，附黄金 RTL 与 cocotb TB）不进 train/val/test 划分，用 `python -m rtlcodingagent.data.grade_difficulty --example` 单独验证。
- 默认训练为单模型 `SFT -> RL`（`make train-pipeline` = `train-sft` -> `sft-merge` -> `train-grpo`），采用组绑定的混合白盒 harness（`mimocode-agent` | `codex-agent` | `cc-agent`）：同一 batch 混合多种 harness，每个 GRPO 组只绑定一个 harness。GRPO 采用 MiMo verl 异步部分 rollout，staleness 上界 4（`trainer.v1` `colocate_async`）。OPD 仅作为 RL 之后的可选 MOPD 模型合并手段（`MOPD_ENABLED=true make train-mopd`），默认关闭。

| 阶段 | 模块 | 技术栈 |
|---|---|---|
| 数据 | `rtlcodingagent/data/` | HF datasets, git, DuckDB + Parquet, MinHash, slang/verible, 双仿真验证；Ray Data 分布式漏斗 |
| 模型 | `docs/model-selection.zh.md` | 默认学生 `Qwen/Qwen3.5-9B`（原生思考）+ 4-bit QLoRA SFT；可选 MiMo-V2.6-Flash / Pro 扩展线（MIT） |
| 训练 | `rtlcodingagent/train/` | 难题云端教师 SFT（阿里云百炼 Qwen4 等）+ 中等题 GRPO / DAPO RL + RL 后可选 MOPD 模型合并（默认关闭），递进稠密 reward（语法 -> 功能 -> PPA） |
| 推理 | `rtlcodingagent/serve/` | vLLM OpenAI-compatible 服务（TP / PP / DP + 专家并行，mp 或 ray executor），rollout / 评测 / 消费者共用 |
| Harness | `rtlcodingagent/harness/`, `rtlcodingagent/sandbox/` | 组绑定混合 harness：mimoagent（`mimo-oss` 分支）的 `mimocode-agent` \| `codex-agent` \| `cc-agent`，同一种 EpisodeTrace；Docker EDA 沙盒或免 Docker 本地 `make sandbox-local`（Icarus + Verilator + cocotb + Yosys + OpenSTA） |
| 评测 | `rtlcodingagent/eval/` | VerilogEval, RTLLM, CVDP（开源 split），pass@k reporter 带失败归因 |
| 安全 | `docs/safety-playbook.zh.md` | 发布前红蓝对抗门：reward hacking、验证器漏洞、硬件木马、污染检查；分层门，每个攻击都变成回归测试 |
| 运维 | `rtlcodingagent/telemetry/`, `rtlcodingagent/dashboard/` | OpenTelemetry, Prometheus, Grafana, trace store, 带标注 / 反馈 / 测试标签的八阶段 smoke dashboard, 本地反馈采集器, 数据/评测看板, 发布门 |

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make sandbox-build     # 构建 EDA 沙盒镜像
SANDBOX_REPLICAS=4 make sandbox-up   # 验证副本池
make telemetry-up      # collector + prometheus + pushgateway + grafana
make serve             # vLLM 端点 :8000（TENSOR_PARALLEL_SIZE / ENABLE_EXPERT_PARALLEL）
make data              # 漏斗 -> split -> Pass@8 分级 -> 难题教师 SFT 数据 -> 中等题 RL 池
make cluster-up        # KubeRay 集群（或在每台 VM 上跑 deploy/ray/node.sh）
make data-ray          # Ray Data 分布式漏斗
make teacher-sft-plan  # 离线检查云端难题教师计划（真正运行需在 .env 配 DASHSCOPE_API_KEY）
make train-sft         # ms-swift 4-bit QLoRA SFT（Qwen/Qwen3.5-9B）-> artifacts/ckpt/sft-qlora
make sft-merge         # LoRA 合并为 bf16 -> artifacts/ckpt/sft（RL 输入模型）
make sandbox-local     # 本机原生沙盒 127.0.0.1:8080（用 ~/homebrew/bin 的 EDA 工具 + .venv cocotb，免 Docker）
make grade-difficulty  # 对 STUDENT_BASE_URL 的学生做 Pass@8 分级（本地 Pass@2：make grade-difficulty-local）
make train-grpo        # 中等题 verl GRPO（组绑定混合 harness，staleness=4 异步）；train-grpo-pro：Megatron 8 节点
make train-pipeline    # 默认主流程：train-sft -> sft-merge -> train-grpo
make train-mopd        # RL 后可选 MOPD：不带 MOPD_ENABLED=true 时直接跳过
make eval              # pass@k 套件 + reporter + 回归门
make dashboard         # Streamlit 看板：数据漏斗、评测榜、坏例
make smoke             # CPU smoke episode + 带标注 / 反馈标签的八阶段 dashboard（golden 档）
make smoke-open100     # 用 100 条真实开源 RTL 样本跑离线数据阶段 smoke
make internal-benchmark   # 重新生成冻结的内部 benchmark manifest
SMOKE_WITH_MODEL=1 make smoke   # 可选模型档
make test lint typecheck   # 纯 CPU 检查：lint、类型、单元测试
```

`make test lint typecheck` 与 `make smoke` 可在 CPU 上运行。smoke runner 写出
`artifacts/smoke/dashboard.html`（带 ANNOTATION、FEEDBACK、PEOPLE、DOCS、TEST 标签、
示例账号登录、账号切换与按角色限制标签权限的账号菜单、本轮本地遥测与双语子文档的八阶段双语 dashboard）；
FEEDBACK 标签提交到本地反馈采集器
（`python -m rtlcodingagent.harness.user_feedback_collector serve`，
`http://127.0.0.1:8787/feedback`）。已核验且同意的提交导出为数据增强候选。训练与推理
配置为计划产物；CI 只运行 CPU 测试。

带检查点与故障排查的逐步教程见 `docs/tutorial.zh.md` 与项目主页；集群拓扑与容量估算见
`docs/distributed.zh.md`。

以上命令均不需要商业 EDA license。商业工具（VCS / Design Compiler / PrimeTime / UVM 仿真器）
经 `docs/eda-semantic-delta.zh.md` 的适配器契约支持。

## 设计文档

- `docs/engineering-challenges.zh.md` - 逐阶段项目难点与麻烦点、关键设计判断、
  人与AI分工、期望结果与验收条件
- `docs/architecture.zh.md` - 组件、rollout/验证/训练解耦、同步 vs 异步
- `docs/distributed.zh.md` - Ray 集群拓扑、并行轴、容量数学、故障模式
- `docs/tutorial.zh.md` - 完整演练：clone -> 沙盒 -> 数据 -> SFT/RL（可选 MOPD）-> 评测 -> 运维
- `docs/model-selection.zh.md` - 双线基模、教师分级、蒸馏合法性、Pro/Flash 关系
- `docs/training-objectives.zh.md` - SFT / RLVR 默认阶梯、可选 RL 后 MOPD、KL 形式化、组绑定混合 harness RLVR、staleness=4 异步 GRPO、MiMo/CodeMidas 可借鉴点、消融
- `docs/reward-design.zh.md` - 递进稠密 reward 阶梯、反 hacking、标定
- `docs/data-spec.zh.md` - 样本 schema、端口元数据、PPA 约束、split、SFT 蒸馏视图
- `docs/data-splits.zh.md` - 任务划分清单、难度与模块字段、数据集复用规则
- `docs/scale-and-units.zh.md` - 单位口径与各阶段体量目标
- `docs/dataset-budget.zh.md` - 子集统计估算（条数、token、内存、单条大小）与配比方法
- `docs/eda-semantic-delta.zh.md` - 开源 vs 商业 EDA 语义、适配器契约
- `docs/ops-runbook.zh.md` - telemetry、SLO、留存、坏例挖掘与响应阶梯、反馈采集、上线前检查清单、发布门
- `docs/safety-playbook.zh.md` - 发布前红蓝对抗门、reward-hacking 探针、发布门
- `docs/ic-task-taxonomy.zh.md` - 流程到任务方法与 DE/DV/DFT/SYN/STA/PD/K库/IP 目录
- `docs/context-ontology.zh.md` - 本体、Context pack、Skill 注册表、Tool 契约
- `docs/eval-signoff.zh.md` - coverage instrumentation 与开源流程 signoff 代理门
- `docs/trajectory-schema.zh.md` - 含工程师修正的六段轨迹
- `docs/smoke-test.zh.md` - 本地 smoke episode：计数器种子任务、golden vs 9B rollout 两档、验收条件

每篇文档均有英文版（同名去掉 `.zh`）。

## 参考文献

- Xiaomi LLM-Core Team. "MiMo-V2.6: Scaling Reinforcement Learning Towards
  Self-Improvement." arXiv:2610.11959 (2026)。引用于分组 agentic 评分、多层
  reward-hacking 防御与异步 RL 拓扑（`docs/reward-design.zh.md`、
  `docs/distributed.zh.md`）。
- Xiaomi LLM-Core Team. "MiMo-V2-Flash Technical Report." arXiv:2601.02780 (2026)。
  引用于 MOPD（多教师 on-policy 蒸馏）目标（`docs/training-objectives.zh.md`）。
- [XiaomiMiMo/mimoagent](https://github.com/XiaomiMiMo/mimoagent)（`mimo-oss` 分支）。引用于白盒
  `MimocodeAgent`、`CodexAgent`、`CCAgent` rollout 循环，作为三个组绑定 RL harness
  （`rtlcodingagent/harness/harness_registry.py`）。
- CodeMidas（[arXiv:2609.22068](https://arxiv.org/abs/2609.22068)）。参考其隐藏验证器任务构造、干净容器
  参考解全过/初始代码全败校验与混合通过/失败题过滤（`docs/training-objectives.zh.md`）。
- [XiaomiMiMo/MiMo-V2.6-RL-oss](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss)
  （Apache-2.0）。引用于 RL 行契约（`agent_name`、`reward_model`、`instance_json`）、
  逐实例 Docker 环境与规则式验证器（`docs/data-spec.zh.md`）；数据集本身没有 RTL 任务。

发布前先过红蓝安全手册（`docs/safety-playbook.zh.md`）；金丝雀与回滚门随后落在运维。

## 消费者

第三方编程 Agent 把所服务 endpoint 当作普通客户端消费：

- `consumers/pi-demo/` — [Pi](https://github.com/earendil-works/pi)（MIT）：OpenAI-compatible provider 配置
- `consumers/codex-demo/` — [Codex](https://github.com/openai/codex)（Apache-2.0）：自定义 `model_providers` 配置
- `consumers/claude-code-demo/` — [Claude Code](https://github.com/anthropics/claude-code)：同一 endpoint 上的 Anthropic Messages 路由
- `consumers/mimo-code-demo/` — [MiMo Code](https://github.com/XiaomiMiMo/MiMo-Code)：Custom Provider 配置
- `consumers/deepseek-harness-demo/` — [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)（MIT）：`cordis.patch.yml` 中的自定义 OpenAI-compatible provider

以上五个（含 Pi）都只是所服务模型 endpoint 的下游客户端，不是训练 harness；RL 训练使用
`rtlcodingagent/harness/harness_registry.py` 中的三个 mimoagent 白盒循环（`mimocode-agent`、
`codex-agent`、`cc-agent`）。

## 许可证

MIT——见 [LICENSE](LICENSE)。引用的模型权重各自保留其原有许可证
（见 `docs/model-selection.zh.md`）。
