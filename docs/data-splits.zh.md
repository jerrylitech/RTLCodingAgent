
# 数据划分

本文定义划分粒度、任务描述字段、内部 benchmark 层，以及 SFT、RL、可选 RL 后 MOPD 与评测之间
哪些数据可以复用、哪些不能。

## 整体架构

```mermaid
flowchart TB
    subgraph TRAINABLE["可训练池"]
        raw["原始来源<br/>kind 不是 eval_only"] --> verified["artifacts/verified.jsonl"]
        verified --> split["task_split.py<br/>按 split_group 的 SHA-256，seed 42"]
        split --> manifest["artifacts/splits/manifest.json"]
        split --> train["train 95%"]
        split --> val["val 2.5%"]
        split --> test["test 2.5%"]
        train --> sft["SFT 训练集"]
        train --> rl["RL（中等题）/ 可选 MOPD prompt"]
        val --> select["checkpoint 选择"]
        test --> iid["IID 回归报告"]
    end
    subgraph EVALONLY["Eval-only 套件，划分前即剔除"]
        internal["内部 benchmark<br/>人工策划、冻结、版本化"]
        external["外部 benchmark<br/>VerilogEval / RTLLM / CVDP"]
    end
    internal --> bmanifest["artifacts/benchmarks/internal/manifest.json"]
    internal --> gate["eval runner + 晋升门"]
    bmanifest --> gate
    external --> gate
    gate --> report["评测报告<br/>切片 + 外部套件"]
    internal -.->|"任务 ID 与 split_group 不重叠"| split
```

`test` 是同一已验证池中的 IID 回归切片，不能替代内部 benchmark：它的规模和切片分布
由随机划分决定，而内部 benchmark 是人工策划、分层且版本固定的。

## 划分单元与清单

`artifacts/verified.jsonl` 是规范化的已验证数据池。`rtlcodingagent/data/task_split.py` 用
确定性 SHA-256 桶为每个任务分配唯一划分，键为 `split_group`（缺失时回退 `id`），seed 42：

| 划分 | 比例 | 用途 |
|---|---|---|
| train | 95% | SFT（难题教师轨迹）、RL rollout（中等题）、可选 RL 后 MOPD prompt |
| val | 2.5% | checkpoint 选择与早停 |
| test | 2.5% | 最终 IID 回归与内部对照；不参与调参 |

`rtlcodingagent/data/split.py` 写出 `artifacts/splits/manifest.json`，记录 seed、比例、计数以及
每个任务的 `{split, source, module_scope, difficulty}`。下游 builder 都读取同一份分配。
`split_group` 保证同一来源、仓库或设计族的任务落在同一划分。

`artifacts/splits/manifest.json` 结构：

| 字段 | 含义 |
|---|---|
| `policy` | `task-split-v1` |
| `seed` | 确定性划分种子，当前为 42 |
| `ratios` | `train` / `val` / `test` 比例 |
| `counts` | 各划分的组数 |
| `task_ids` | 任务 ID 到 `split_group` 的映射，用于不重叠检查 |
| `assignments` | `split_group` 到 `{split, source, module_scope, difficulty}` 的映射 |

划分清单只包含可训练任务。内部 benchmark 任务在划分前即被剔除，并登记在独立清单中。

## 评测分层

| 层次 | 来源 | 用途 | 训练使用 |
|---|---|---|---|
| val | 已验证划分的 2.5% | checkpoint 选择与早停 | 永不训练 |
| test | 已验证划分的 2.5% | 最终 IID 回归与对照 | 永不训练、永不调参 |
| 内部 benchmark | 冻结的 `eval_only` 注册表 | 能力验收门与切片汇报 | 划分前剔除 |
| 外部 benchmark | VerilogEval / RTLLM / CVDP | 跨模型横向比较 | 永不训练；评测时新克隆 |

## 模块范围与经验难度

两个字段独立：

| 字段 | 取值 | 来源 | 稳定性 |
|---|---|---|---|
| `module_scope` | `single-module`、`multi-module` | normalize 阶段统计 RTL 模块声明数量 | 由 RTL 确定性得出 |
| `difficulty` | `easy`、`medium`、`hard`、`unrated` | 模型 pass 率或 reward 分布 | 评测证据变化时重算 |

`rtlcodingagent/data/task_difficulty.py` 使用以下规则：

课程路由（`classify_sample_difficulty(passes, samples)` 与 `difficulty_route`）：

1. `rate = passes / samples`：`rate < 0.25` -> `hard`（`route: "sft"`），`rate > 0.75` ->
   `easy`（`route: "discard"`），其余 -> `medium`（`route: "rl"`）；`passes <= 0` 记为 `hard`。
   Pass@8（`samples=8`、`temperature=0.8`、`top_p=0.8`）即：8 次对 0-1 次难、对 2-6 次中、对 7-8 次易。
2. 本地测试模式（`classify_local_test_difficulty(passes, samples=2)`，`make grade-difficulty-local`）：
   对 2 次为 `easy`（不进 RL），对 1 次为 `medium`（进 RL），对 0 次为 `hard`（进教师 SFT）。
3. 没有 rollout 或分级证据时，`verified.jsonl` 与 manifest 中保持 `unrated`；`grade_difficulty`
   把经验分级写到 `artifacts/difficulty/task_grades.json`，`build_rl_task_pool.py` 优先读它，
   它是 `build_rl_task_pool.py` 与 `teacher_sft.py` 唯一读取的难度来源（另可回退显式
   `student_difficulty`）。`trajectory_stats.json` 记录的是教师模型 Pass@2 rollout 统计，绝不作为学生
   难度的回退；未分级任务保持 `unrated`，既不进入 `RL_MEDIUM_ONLY=1` 中等题池，也不进入难题教师 SFT。

`classify_difficulty`（`pass_rate` 0.5 / 0.75 阈值或 `mean_reward` 0.75）仅作为评测分数分布的汇总
辅助函数，不作课程路由。难度绝不按 cell 规模、模块数量或 timing 等结构标签赋值。

独立示例任务 `data/examples/example/task.json`（`id: "example"`、`role: "example"`）设计上不进
任务划分 manifest，没有 manifest `split`，不计入 train/val/test 数量，也不计入 `summarize` 路由统计。

## 内部 benchmark 层

内部 benchmark 是独立于随机划分的、人工策划并冻结的 `eval_only` 套件：

- **存放位置**：`data/benchmarks/internal/tasks.jsonl` 保存人工策划的任务行，golden RTL
  与 cocotb testbench 分别放在 `data/benchmarks/internal/rtl/` 与
  `data/benchmarks/internal/tb/`；`artifacts/benchmarks/internal/manifest.json` 由这些
  任务生成。
- **隔离规则**：benchmark 任务 ID 与 `split_group` 绝不出现在 `artifacts/verified.jsonl`
  或 `artifacts/splits/manifest.json`，也绝不进入 SFT、RL 或 MOPD。
- **组成原则**：任务覆盖 `capability_slice`、`module_scope`、`difficulty`、来源与检查项
  （syntax、function、PPA）；每条任务在适用时携带 golden RTL、testbench 与 PPA 目标。
  v1 seed 包含 6 条手写 RTL 任务（5 条 single-module、1 条 multi-module）；其 golden RTL
  已在 cocotb 下通过 Icarus 与 Verilator 双仿真。
- **冻结身份**：`benchmark_id` 与 `version` 固定套件；manifest 记录产物与任务摘要。
  修改任务时发布新版本，不在原版本上就地修改。

### 生命周期

```mermaid
flowchart LR
    curate["策划任务<br/>golden RTL + TB + PPA"] --> verify["双仿真验证<br/>+ signoff 检查"]
    verify --> freeze["冻结 tasks.jsonl<br/>benchmark v1"]
    freeze --> manifest["manifest.json<br/>切片 + 摘要"]
    manifest --> disjoint["不重叠检查<br/>对照划分清单"]
    disjoint --> gate["验收评测<br/>按切片汇报"]
    gate --> rotate["退役 v1<br/>发布 v2"]
    freeze -.->|"永不进入"| train["已验证池<br/>train / val / test"]
```

### Manifest 设计

`rtlcodingagent/data/internal_benchmark.py` 负责生成并校验清单。`make internal-benchmark`
读取 `data/benchmarks/internal/tasks.jsonl`（按该目录解析可选的 `rtl_file` 与
`tb_file` 引用），写出 `artifacts/benchmarks/internal/manifest.json`；若任一 benchmark
任务 ID 或 `split_group` 与划分清单重叠则直接失败。`rtlcodingagent/eval/benchmark_adapters.py`
把这些已跟踪任务暴露为 `internal` 评测套件。

```json
{
  "policy": "internal-benchmark-v1",
  "benchmark_id": "internal-rtl",
  "version": "v1",
  "role": "acceptance_gate",
  "eval_only": true,
  "frozen": true,
  "counts": {
    "total": 6,
    "by_source": {"internal": 6},
    "by_module_scope": {"single-module": 5, "multi-module": 1},
    "by_difficulty": {"unrated": 6},
    "by_capability_slice": {"rtl-gen": 6}
  },
  "contamination": {
    "ngram": 8,
    "max_overlap": 0.2,
    "status": "required",
    "checked_against": "artifacts/splits/manifest.json"
  },
  "tasks": {
    "ib-1": {
      "task_id": "ib-1",
      "split_group": "internal-rtl:priority_encoder",
      "source": "internal",
      "eval_only": true,
      "capability_slice": "rtl-gen",
      "module_scope": "single-module",
      "difficulty": "unrated",
      "checks": ["syntax", "function"],
      "license": "internal",
      "golden_rtl_sha256": "sha256:...",
      "tb_sha256": "sha256:...",
      "digest": "sha256:..."
    }
  }
}
```

| 字段 | 含义 |
|---|---|
| `policy` | `internal-benchmark-v1` |
| `benchmark_id`、`version` | 冻结套件身份，随每次评测上报 |
| `role` | `acceptance_gate` |
| `eval_only`、`frozen` | 不变量；benchmark 行永不作为训练输入 |
| `counts` | 用于覆盖度检查的切片计数 |
| `contamination` | 8-gram 污染门与对照的划分清单 |
| `tasks` | 任务 ID 到冻结任务记录的映射 |

单条任务字段：

| 字段 | 含义 |
|---|---|
| `task_id` | 稳定 benchmark 任务 ID |
| `split_group` | 与训练划分做不重叠检查的键 |
| `source`、`license` | 来源与许可证记录 |
| `eval_only` | 内部 benchmark 任务恒为 `true` |
| `capability_slice` | 汇报切片，如 `rtl-gen`、`rtl-repair`、`tb-gen` |
| `module_scope`、`difficulty` | 与规范样本 schema 语义一致 |
| `checks` | 验收检查项：syntax、function 以及适用时的 PPA |
| `golden_rtl_sha256`、`tb_sha256`、`digest` | 冻结的产物与任务摘要 |

## 各数据集职责

| 数据集 | 来源 | train | val | test | 职责 |
|---|---|---|---|---|---|
| SFT | Pass@8 难题 train + 云端教师（默认）；本地 Pass@2 plain 视图（回退/本地模式） | `artifacts/sft/teacher_hard/train.jsonl` -> `train_set.jsonl` | 仅评测 | 仅报告 | 模仿验证通过的思维与 RTL |
| RL | 中等题 train（`route: "rl"`），组绑定 `mimocode-agent` / `codex-agent` / `cc-agent` | `artifacts/rl/train.parquet` | `artifacts/rl/val.parquet`（有学生中等题前为 0 行） | `artifacts/rl/test.parquet`（只读评测） | 可验证奖励优化 |
| MOPD（可选，默认关） | RL 之后的学生 rollout（RL / 专家 prompt） | 复用 RL 后 prompt | `artifacts/rl/val.parquet` | 只读报告 | 经在线蒸馏做模型合并 |
| 内部 benchmark | 策划的 `eval_only` 注册表 | 无 | 无 | 无 | 验收门与切片汇报 |
| 外部 benchmark | VerilogEval、RTLLM、CVDP | 无 | 无 | 无 | 外部横向比较，新克隆 |

SFT 视图：

- `artifacts/sft/teacher_hard/train.jsonl`（默认 SFT 来源）：只针对 Pass@8 难题 train 任务生成的
  云端教师轨迹（`rtlcodingagent/data/teacher_sft.py`），含 `reasoning_content` 与最终 RTL；所有教师
  都解不出的题丢弃。
- `artifacts/sft/train.jsonl`、`val.jsonl`、`test.jsonl`：plain spec -> RTL messages。
- `artifacts/sft/trajectories/train.jsonl`：只用 train 构建的本地拒绝采样轨迹视图
  （`build_sft_views.py`），采样参数见 `sampling_settings`（Pass@8 或本地 Pass@2），仅保留双仿真
  通过者；计数与难度写入 `artifacts/sft/trajectory_stats.json`。
- `artifacts/sft/train_set.jsonl`：唯一 SFT 训练输入，由 `SFT_DATA_MODE` 决定（默认 `teacher-hard`；
  `local-pass2` 把 plain train 与本地轨迹视图拼在一起）。

RL 任务行在 `extra_info.instance_json` 中携带 `split`、`module_scope`、`difficulty` 与 `route`，
顶层 `agent_name` 在 `mimocode-agent`、`codex-agent`、`cc-agent` 间轮转（一个 GRPO 组内的所有 rollout
共享同一 harness）。默认 `RL_MEDIUM_ONLY=1` 只保留学生分级 `difficulty == "medium"` 的任务（本地
Pass@2 下 1 次通过为 medium，故本地 2/2 易题与 0/2 难题都不进 RL train）。`unrated` 或教师统计标签
都不进入：在起学生 endpoint 跑 `make grade-difficulty`（Pass@`DIFFICULTY_SAMPLES`，仓库 `.env` 当前为 3）或 `make grade-difficulty-local`
（Pass@2）之前，当前中等题 RL parquet 为 0 行。规范 `val`/`test` ID 绝不进入 RL 训练行。

## 复用矩阵

| 数据类型 | SFT | MOPD（可选） | RL | Benchmark | 规则 |
|---|---|---|---|---|---|
| 已验证 train 任务 | 复用 | 通过 RL prompt 复用 | 复用 | 不可 | manifest 划分必须是 `train` |
| 已验证 val 任务 | 不训练（仅评测） | 开启 MOPD 时仅用 val prompt | val prompt（仅评测） | 不可 | 只读选择与监控 |
| 已验证 test 任务 | 不可 | 仅报告 | 仅报告 | 不可 | 不训练，不参与超参与 checkpoint 选择 |
| SFT train 视图 | - | 不可 | 不可 | 不可 | 只用 SFT train 生成 |
| RL train prompt（中等题） | 不复用（SFT 用难题教师轨迹） | 仅 RL 后开启 MOPD 时复用 | 池来源 | 不可 | MOPD 开启时在 RL 后消耗同一批 prompt |
| RL val/test | 不可 | 仅 val / test 仅报告 | 仅评测 | 不可 | 共享规范 ID，绝不进训练更新 |
| 内部 benchmark 任务 | 不可 | 不可 | 不可 | 来源池 | `eval_only`；ID 不重叠；绝不进入已验证池或划分 |
| 外部 benchmark 套件 | 不可 | 不可 | 不可 | 来源池 | `eval_only`，绝不进入已验证池或任何划分 |

允许的复用：

- 可选的 RL 后 MOPD 在 RL 结束后才复用 medium RL train prompt（及各领域专家 prompt 池），没有
  独立标注语料，由教师 token logprobs 与沙盒结果 reward 提供监督。
- SFT 与 RL 来自同一规范 train 划分，但默认取不同难度桶：SFT 模仿 `hard` 题上的云端教师轨迹，
  RL 在学生分级的 `medium` 题上以组绑定混合 harness 优化 rollout；桶标签与共享划分都在 manifest
  与统计文件中记录。
- SFT、RL、可选 MOPD 可以在相同规范 val/test ID 上评测，这些行不进入任何训练更新。
- 任意阶段的 checkpoint 都可以在全部内部与外部 benchmark 套件上评测，报告携带 benchmark
  版本与摘要。
- `test` 作为 IID 回归切片与内部 benchmark 切片并列汇报，其结果不合并进训练池，也不替代
  内部 benchmark。

不允许的复用：

- 内部与外部 benchmark 任务绝不进入 `artifacts/verified.jsonl`、SFT 视图、RL 池或 MOPD prompt；`example` 示例资产同样不进入。
- 内部 benchmark 的身份、切片标签或摘要绝不用于筛选训练数据、调超参或重跑 checkpoint 选择。
- 划入 `val` 或 `test` 的任务绝不进入任何训练视图，包括轨迹采样及其拒绝过滤。
- `test` 任务绝不用于早停、超参搜索或数据筛选。
- 同一任务在 SFT 与 RL 构建间不得改变划分；更换 seed 必须重建 manifest 并重报所有评测切片。

## 训练前检查

1. `artifacts/splits/manifest.json` 存在，计数与已验证池一致。
2. 任一 `split_group` 或任务 ID 不会出现在多个划分。
3. SFT 轨迹 builder 只读取 train；`make data` 记录各视图 kept/dropped。
4. RL `train`、`val`、`test` Parquet 在 `extra_info.instance_json` 中携带 manifest 划分。
5. `artifacts/verified.jsonl` 中不存在任何 `eval_only` 行；划分构建器遇到此类行直接拒绝，
   不会为其分配划分。
6. 启用内部 benchmark 时，`artifacts/benchmarks/internal/manifest.json` 存在并包含
   `eval_only: true`、冻结任务摘要与切片计数；`validate_disjoint` 证明 benchmark 任务 ID
   与 `split_group` 均不与划分清单重叠。v1 seed 可用 `make internal-benchmark` 重新生成。
7. benchmark 来源保持 `eval_only`；外部套件在评测时新克隆，污染门保持干净
   （`docs/safety-playbook.zh.md`）。
