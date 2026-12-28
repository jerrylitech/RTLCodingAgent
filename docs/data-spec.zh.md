
# 数据规范

一条样本携带两种训练范式所需的全部字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `id` | str | 与内容无关的稳定 id |
| `source` | str | 来源数据集 / 仓库 |
| `spec` | str | 五要素指令规范，由教师从参考 RTL 反向生成 |
| `rtl` | str | 参考（黄金）RTL |
| `tb` | str | 黑盒测试平台，由教师从参考 RTL 正向生成 |
| `tb_kind` | enum | `cocotb`（开源可执行）或 `uvm`（仅生成轨） |
| `tb_quality` | object | TB 可靠性门结果：Verilator branch/toggle 覆盖率 + 变异分数 |
| `is_filtered` | bool | SFT 轨迹标记：仅保留双仿真验证通过者 |
| `module_scope` | enum | `single-module` 或 `multi-module`，由 RTL 模块声明数量推出 |
| `difficulty` | enum | `easy`、`medium`、`hard` 或 `unrated`；主流程 Pass@8 按通过率区间（`<0.25` 难、`0.25-0.75` 中、`>0.75` 易），本地 Pass@2 按 0/1/2 次通过（未分级前为 `unrated`）；绝不来自结构 |
| `eval_pass_rate` | float | 可选 rollout pass 率，用于反推难度 |
| `eval_mean_reward` | float | 可选平均 reward，pass 率缺失时使用 |
| `port_meta` | object | 解析出的端口：名字、方向、位宽；spec/RTL/TB 严格对齐 |
| `ppa` | object | PPA reward 层的目标 `{clock_ns, liberty, activity, area_um2, power_mw}` |

`module_scope` 与 `difficulty` 是两个独立字段。`module_scope` 是结构字段，在 normalize 阶段计算；
`difficulty` 是经验字段，只在有模型 rollout 或评测结果后赋值。推导规则与划分清单见
`docs/data-splits.zh.md`。

## 格式

- 流水线中间产物：JSONL，一行一条，UTF-8。
- SFT：由 schema 派生的 `messages` 格式；任务级共享划分 95 / 2.5 / 2.5，seed 42，
  固化在 `artifacts/splits/manifest.json`（`docs/data-splits.zh.md`）。
- RL：verl Parquet 行，遵循 MiMo-V2.6-RL-oss 契约——`data_source`、`ability`、
  `agent_name`、`prompt`、`reward_model`（`ground_truth`、`style`）、`extra_info`
  （`dataset_type`、`index`、`instance_id`、`instance_json`）——加同一过滤池转换出的
  ms-swift JSONL 视图。两个视图都是生成的，从不手改。
- 组绑定混合 harness 行：`agent_name` 在 `HARNESS_MIX = ("mimocode-agent", "codex-agent", "cc-agent")`
  （`rtlcodingagent/harness/harness_registry.py`）中按行轮转（`mix[i % 3]`）。verl 把同一行复制 `n`
  次组成一个 GRPO 组，因此组内全部 `n` 条 rollout 共享该行 harness，对应 MiMo-V2.6 论文 6.2 节
  “a single batch mixes several harnesses, with each training sample group bound to one harness”。
  行内运行 [mimoagent](https://github.com/XiaomiMiMo/mimoagent) `mimo-oss` 分支的白盒
  `MimocodeAgent` / `CodexAgent` / `CCAgent` 循环。`extra_info.instance_json` 打包逐实例环境（`cwd`、`docker_image`、
  `problem_statement`、端口元数据、PPA 目标），与开源数据集打包 Docker 实例的方式一致；
  `reward_model.style` 保持 `rule`，因为验证器是沙盒，不是裁判模型。
  MiMo-V2.6-RL-oss 没有 RTL 子集：我们借的是行/环境契约与验证器纪律，不是它的数据。
  `instance_json` 中同时记录路由后的 `difficulty` 与 `route`（中等题为 `rl`）。
- 示例任务资产：`data/examples/example/task.json`（`id: "example"`、`role: "example"`、顶层模块
  `example_rr4`，含 `port_meta` 与 `difficulty_routing`）同目录附黄金 RTL `example_rr4.v` 与 cocotb
  测试台 `test_example_rr4.py`。它是固定的完整示例，用于 smoke 检查与
  `python -m rtlcodingagent.data.grade_difficulty --example`，绝不写入 `verified.jsonl` 或
  `artifacts/splits/manifest.json`；`summarize` 也会跳过 `role == "example"` 的记录。

## SFT 视图（蒸馏）

默认 SFT 使用**难题教师轨迹**（`SFT_DATA_MODE=teacher-hard`）。主流程用 Pass@8 给学生
`Qwen/Qwen3.5-9B` 定难度（`temperature=0.8`、`top_p=0.8`）：通过率 `<0.25`（8 次对 0-1 次）为
`hard`，进教师 SFT；`0.25-0.75`（对 2-6 次）为 `medium`，进 RL；`>0.75`（对 7-8 次）为 `easy`，
直接舍弃。本地 test 保持 Pass@2（`DIFFICULTY_LOCAL_TEST=1` 或 `make grade-difficulty-local`）：
对 2 次易、1 次中、0 次难。通过率区间由 `classify_sample_difficulty` 实现，Pass@2 规则由
`classify_local_test_difficulty` 实现。难度标签**只认学生**：只读
`artifacts/difficulty/task_grades.json`（学生 `STUDENT_BASE_URL` rollout）或显式 `student_difficulty`。
历史 `artifacts/sft/trajectory_stats.json` 中的 Pass@2 是教师模型的测算结果，绝不作为学生难度读取
（`resolve_task_difficulty`）；未分级的题保持 `unrated`，在运行 `make grade-difficulty` 或
`make grade-difficulty-local` 之前，`RL_MEDIUM_ONLY=1` 产出的中等题 parquet 池为 0 行（保留合法 6 列 schema）。
同时采用 CodeMidas 式隐藏验证器纪律：参考测试台默认不放进 agent 工作目录（`EXPOSE_TESTBENCH=0`），
只在 reward 打分时注入。

- **难题教师轨迹（主流程，`teacher_sft.py`）**：划分为 `train` 且分级为 `hard`（`route == "sft"`）
  的任务发送给阿里云百炼强模型教师（`HARD_TEACHER_MODELS`，默认 `qwen4-max`，回退 `qwen3.7-plus`），
  请求带 `enable_thinking: True`，密钥从环境变量 `DASHSCOPE_API_KEY` 读取。按教师顺序与单教师尝试
  预算（`HARD_TEACHER_ATTEMPTS` 默认 2 次）尝试，直到集满 `HARD_TEACHER_PER_TASK`（默认 1 条）条验证
  通过的轨迹。仅保留最终 RTL 在 Icarus 与 Verilator 上都通过任务 TB 的样本；所有教师都解不出的题写入
  `dropped_ids` 并丢弃。assistant 消息把思考放在 `reasoning_content`、最终 RTL 放在 `content`
  （Qwen3.5 chat template 由 `reasoning_content` 渲染 `<think>`）。产物写入
  `artifacts/sft/teacher_hard/train.jsonl` 与 `stats.json`。
- **本地 Pass@2 轨迹视图（`build_sft_views.py`，用于 `local-pass2` 模式或缺省回退）**：每任务采样 G 次
  （`sampling_settings` 默认 8，`DIFFICULTY_LOCAL_TEST=1` 时为 2），仅保留双仿真通过轨迹，支持开
  思考模型的推理参数（`_thinking_enabled`）。写入 `artifacts/sft/trajectories/train.jsonl` 与
  `artifacts/sft/trajectory_stats.json`（逐任务记录 `passes`、`samples`、`difficulty`、`route`、
  `temperature`、`top_p`）。
- **plain IFT**：spec -> RTL（`rtlcodingagent/data/split.py`）。

`artifacts/sft/train_set.jsonl` 是 `build_sft_train_set.py` 按 `SFT_DATA_MODE` 拼出的 SFT 训练输入
（默认 `teacher-hard`；若 `teacher_hard/train.jsonl` 尚未生成则警告并回退到本地视图）。
`sft.yaml` 用 4-bit QLoRA 在 `Qwen/Qwen3.5-9B` 上训练该文件（`make train-sft`，输出到
`artifacts/ckpt/sft-qlora`）。

## 黄金代码用法

本仓库的黄金代码指样本的参考 `rtl` 与由它生成的黑盒 `tb`。它锚定数据构造与验证，
不复制进训练目标，也不做字符串相似度比较。

- `spec` 由参考 RTL 按五要素 instruction 规范（`功能定义` / `接口契约` / `关键行为` / `关键约束` /
  `设计意图`）反向生成，`tb` 由参考 RTL 正向生成。
- 漏斗第 5 道门仅当 TB 在参考 RTL 上通过 Icarus 与 Verilator 且判定一致、Verilator 对参考 RTL
  的 branch/toggle 覆盖率不低于 `TB_COVERAGE_MIN`、且 TB 对参考 RTL 的算子变异体击杀率不低于
  `TB_MUTATION_MIN` 时保留样本（`rtlcodingagent/data/tb_reliability.py`）。只过双仿真不够：
  一个什么都不检查的 TB 也会通过。
- 轨迹样本（Pass@8 难题教师轨迹与本地 Pass@2 视图）仅当产出 RTL 通过同一双仿真 TB 才保留；难度由
  Pass@8 通过率（或本地 Pass@2 通过次数）按上述区间决定。
- RL 依次打语法分、双仿真下逐测试 TB 通过率、`sim_pass` 后的 PPA 分；没有针对黄金 RTL
  的相似度奖励。
- smoke 黄金补丁是记录在案的解，用来跑通 reward 阶梯（reward 1.0，stage `ppa`）；
  它是接线检查，不是质量门。
- 模型卡与开源流程 signoff 代理写明实际跑了哪些检查；不声称商业 DRC/LVS/ERC 与
  golden STA（`docs/eval-signoff.zh.md`）。

## 验证门（漏斗）

1. ingest：收集原始 RTL / 开源配对，记录存储与 token 计数。
2. normalize：注释/空白规范化、端口抽取、推导 `module_scope`。
3. dedup：精确 SHA-256 后 MinHash LSH（阈值 0.8）。
4. align：基于解析器的 spec/RTL/TB 端口对齐；逐级报告 ok 率。
5. verify：双仿真自等价（Icarus 4-state + Verilator 2-state）。仅当 TB 在参考 RTL 上于两个
   仿真器下均通过且判定一致时保留。
6. split：确定性任务级 train/val/test，写入 `artifacts/splits/manifest.json`，
   由 SFT、RL 与可选 RL 后 MOPD 共同复用。

每阶段经 `rtlcodingagent/data/funnel_counters.py` 向 `artifacts/funnel.duckdb` 写 kept/dropped/token 计数；看板只从
该表渲染漏斗，故公开数字可复算。

## PPA 约束

`ppa.liberty` 指定 `rtlcodingagent/sandbox/pdk/` 下的 liberty 文件（nangate45 / sky130）。`ppa.activity` 为
仿真产出的 SAIF/VCD 路径；缺 activity 时用静态默认值，reward 会记录所用模式。