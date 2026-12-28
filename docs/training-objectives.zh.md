
# 训练目标

## 默认阶梯：SFT -> RLVR（MOPD 在 RL 后可选，默认关闭）

默认管线是单模型训练：先用学生难题上的云端教师轨迹做 SFT，再用组绑定的混合 harness
（`mimocode-agent`、`codex-agent`、`cc-agent`）在学生中等题上做 RLVR。OPD 默认不再夹在中间一级；它放到 RL 之后作为 MOPD（多教师在线蒸馏，
模型合并手段）保留，且**默认关闭**（`MOPD_ENABLED=false`）。

| 阶段 | 数据分布 | 监督信号 | 密度 | 仓库入口 | 默认 |
|---|---|---|---|---|---|
| SFT（难题教师轨迹） | Pass@8 难题 train 任务上的静态云端教师轨迹（所有教师都解不出的题丢弃） | 教师 `reasoning_content` + RTL 上的 token 交叉熵 | 稠密但 off-policy | `make train-sft`（`Qwen/Qwen3.5-9B` 4-bit QLoRA）后接 `make sft-merge` | 开 |
| RLVR（GRPO / DAPO） | 学生在学生分级中等题上经组绑定混合 harness 产生的 rollout | 语法 -> 功能 -> PPA 递进 reward | 逐层稠密，每条轨迹一个标量 | `make train-grpo` / `make train-dapo`（或 `make train-pipeline` 跑 SFT -> 合并 -> GRPO） | 开 |
| MOPD（RL 后的 OPD，模型合并） | RL 之后**学生自己的 rollout**（RL prompt） | 教师 logprobs -> 逐 token 反向 KL reward + 门控结果 reward | 稠密且 on-policy | `MOPD_ENABLED=true make train-mopd`（`train-opd` 指向同一入口） | **关** |

主流程难度分级（`make grade-difficulty`，`rtlcodingagent/data/grade_difficulty.py`）对每道
学生题采样 8 次（`temperature=0.8`、`top_p=0.8`，Pass@8）。通过率 `0.25-0.75`（8 次对 2-6 次）
为 `medium`，进 RL；`<0.25`（对 0-1 次）为 `hard`，进云端教师 SFT；`>0.75`（对 7-8 次）为
`easy`，直接舍弃（见 `rtlcodingagent/data/task_difficulty.py` 的 `difficulty_route`）。本地 test
保持 Pass@2（`--local-test` 或 `DIFFICULTY_LOCAL_TEST=1`）：对 2 次易、1 次中、0 次难。仓库另提供
独立示例任务 `data/examples/example/task.json`（`id: "example"`、`role: "example"`、顶层模块
`example_rr4`，附黄金 RTL 与 cocotb TB），不进 train/val/test 划分，可用
`python -m rtlcodingagent.data.grade_difficulty --example` 单独验证打分。

**难度只认学生的规则。** 难度标签只来自学生 endpoint（`STUDENT_BASE_URL`、`STUDENT_MODEL`）上的
学生 rollout，持久化在 `artifacts/difficulty/task_grades.json`。此前那组 Pass@2 数字（`passes 22/26`：
10 易、2 中、1 难）是 `artifacts/sft/trajectory_stats.json` 里记录的**教师模型**拒绝采样结果，属于
教师 rollout 统计而非学生难度，`build_rl_task_pool.py` 与 `teacher_sft.py` 都绝不读取。在连上在线学生
endpoint 跑 `make grade-difficulty`（或本地测试 `make grade-difficulty-local`）之前，学生分级尚未生成
（dashboard 上 `Student Pass@k` 为 `0 / 16`），中等题 RL parquet 池为 0 行（schema 保持合法），
`teacher_sft.py` 的 `hard_train_tasks` 也是 0。本地 Pass@2 学生分级是 Pass@8 区间的粗略近似，跑完整
Pass@8 后会被覆盖。

拒绝采样仍用于过滤教师 SFT 轨迹与本地 Pass@2 轨迹视图：只有最终 RTL 在 Icarus 与 Verilator
双仿真下都通过任务 testbench 的轨迹才保留。它是数据过滤，不是独立训练阶段或独立 checkpoint。

默认取 SFT -> RL、MOPD 放到 RL 后且可选的原因：

- 难题上未训练的学生奖励几乎全零（全错组 advantage 为零）。阿里云百炼强模型教师（默认
  `qwen4-max`，回退 `qwen3.7-plus`，可用 `HARD_TEACHER_MODELS` 覆盖，开启 `enable_thinking`，
  key 从用户 shell 环境变量或仓库根目录 `.env` 的 `DASHSCOPE_API_KEY` 读取）先产出带思考链的可验证解，通过 SFT 把正确解法
  放进策略支撑集；尝试预算内所有教师都解不出的题直接丢弃，不用错误标签训练
  （`rtlcodingagent/data/teacher_sft.py`）。
- 中等题处在组内 advantage 方差非零的可学习区间，在组绑定混合 harness 上做 RL 探索有效。易题
  学生已会做，直接舍弃以节省 rollout 与双仿真算力。
- MOPD 放在 RL 之后是因为这里的定位是**模型合并**：当存在多个独立的 RL/SFT 领域专家（例如 RTL
  生成专家与工具修复专家）时，MOPD 在学生 on-policy rollout 上用教师 token 级 KL 加门控结果
  reward 做融合，缓解多能力合并时的跷跷板效应。单模型训练没有专家可合并，因此默认跳过 MOPD。

公开先例：MiMo-V2-Flash 的后训练范式即 Multi-Teacher On-Policy Distillation（MOPD，
[arXiv 2601.02780](https://arxiv.org/abs/2601.02780) §4.1/§4.4）：通用 SFT -> 领域专化教师
（RL/SFT）-> 学生 on-policy rollout，由教师的 token 级 KL reward **加**可验证结果 reward 共同
监督。MiMo-V2.6 进一步扩展为带前缀条件 rollout 的 MOPD2。反向 KL 在线蒸馏亦即 Thinking
Machines 的表述；GKD（Agarwal et al., 2023）是教师同机全 logits 的变体。

## 形式化

以下公式用于可选的 MOPD（OPD）阶段。对 prompt x 与学生 rollout y ~ pi_S：

```
r_t     = logp_T(y_t | x, y_<t) - logp_S(y_t | x, y_<t)     # 反向 KL 的单样本估计
R       = w_out * R_gated(y) + w_kl * mean_t(r_t)           # OPD_W_OUT=1.0, OPD_W_KL=0.5
```

`R_gated` 即递进稠密 reward（`rtlcodingagent/train/reward.py`、`docs/reward-design.zh.md`）：语法 -> 功能 ->
PPA，语法与功能均取两工具平均。`syntax`、`disagree` 阶段只返回纯结果 reward、
**不给 KL 加成**，因此畸形代码与双仿真分歧绝不会被蒸馏项奖励。
`rtlcodingagent/train/configs/opd.yaml` 中 `kl_coef` 为 0：reward 内的教师 KL
取代参考模型 KL 惩罚。

## 组绑定混合 harness RLVR

训练混合使用 [XiaomiMiMo/mimoagent](https://github.com/XiaomiMiMo/mimoagent) **`mimo-oss` 分支**
（默认 `main` 分支是没有这些类的旧 mini-swe-agent fork）的三个白盒 harness，对应 MiMo-V2.6 论文
6.2 节：“a single batch mixes several harnesses, with each training sample group bound to one harness”。

- 绑定机制：`build_rl_task_pool.py` 按 `HARNESS_MIX = ("mimocode-agent", "codex-agent", "cc-agent")`
  逐行轮转写入 `agent_name`。verl 把一行展开成 `n` 条 rollout 组成一个 GRPO 组，`harness_registry.run_episode`
  按该行的 `agent_name` 分发（若缺 `agent_name`，回退用 group key 的 sha256 哈希稳定选一个）。因此一个
  GRPO 组内所有 rollout 都跑同一个 harness；组内不需要跨 harness 归一化 advantage
  （`algorithm.group_advantage_by_harness: false`），因为同组成员本就同属一个 harness。
- 安装：`pip install 'git+https://github.com/XiaomiMiMo/mimoagent.git@mimo-oss'`。
- 三个 harness（`rtlcodingagent/harness/harness_registry.py`）：
  - `mimocode-agent` -> `MimocodeAgent`（`agent.type: mimocode-agent`）：小写工具 `bash`、`read`、`write`、
    `edit`、`grep`、`glob`、`task`；chat-completions 协议，经 `_MimocodeModelShim` 保留 `reasoning_content`
    与 `tool_calls`。
  - `cc-agent` -> `CCAgent`（`agent.type: cc-agent`）：大写工具 `Bash`、`Read`、`Write`、`Edit`、`Grep`、
    `Glob`；chat-completions 协议；由模型决定 `Compact` 的循环。
  - `codex-agent` -> `CodexAgent`（`agent.type: codex-agent`）：Codex 风格工具面（`ptc=False` 时为
    `exec_command`、`apply_patch`）；mimoagent 的 Codex 客户端要求 **Responses API**
    （`protocol="responses"`，在 `_codex_model` 中经 `get_model` 配置），因此当 `codex-agent` 走 OpenAI
    Responses 客户端时，服务 endpoint 需支持 `/v1/responses`。PTC（依赖 `code-mode-host` 二进制的
    programmatic tool calling）默认关闭（`CODEX_AGENT_PTC=0`），直接跑工具调用而不需要额外二进制；
    在自带 `code-mode-host` 的集群镜像里可设 `CODEX_AGENT_PTC=1` 打开。
- 工作目录与隐藏验证器：每回合独立工作目录包含 `SPEC.md` 与 `instance_json` 上下文，agent 把 RTL 写入
  `dut.v`（或提取时按 `dut.v`、`top.v`、最新非 testbench `.v`/`.sv` 优先级提取）。默认 `EXPOSE_TESTBENCH=0`：
  不把 `test_dut.py` 写进 agent 工作目录，prompt 明确告知参考测试台隐藏、只在评分时使用，agent 可自写
  临时测试并运行 `iverilog` / `verilator`。打分提取最终 RTL，走沙盒上同一个 `compute_reward` 阶梯，
  序列化为同一个 `EpisodeTrace`（`trace.harness = <agent_name>`）。这与 CodeMidas 的隐藏验证器纪律一致：
  防止背测试与 reward hacking；若某任务明确要开放 TB 做 TDD，可显式设 `EXPOSE_TESTBENCH=1`。
- 逐 harness 覆盖：`<NAME>_CONFIG`（`MIMOCODE_AGENT_CONFIG`、`CC_AGENT_CONFIG`、`CODEX_AGENT_CONFIG`）
  指定 YAML 配置（默认 `example_configs/swe_{mimocode,cc,codex}_agent.yaml`），
  `RTLCODINGAGENT_HARNESS_CMD_{MIMOCODE,CC,CODEX}_AGENT` 强制外部命令（主要用于调试；默认仍跑 mimoagent
  白盒循环）。集群 AgentLoop 服务方式可配 verl `rollout.agent.agent_loop_config_path` 或 MiMo 的
  `uni_agent` mimoagent runner（`MIMOAGENT_HARNESS_SPEC` 配 `MIXED_HARNESS_MODE=prompt`，内部按
  `seed + dataset_index` 对 harness 数取模，同样保证同一 prompt 的组绑定一个 harness）。注意：要让 verl
  进程内 AgentLoop 调到本仓库的 `run_episode`，需要在所用 verl 栈里注册自定义 agent loop，不能仅靠
  `grpo.yaml` 的注释假设已自动接上。
- 为什么用组绑定混合 harness（含诚实边界）：同一模型跨工具 schema 与循环节奏训练可减少对单一 harness
  的过拟合。论文自身也有边界说明（7.2 节 Table 7）：MiMo-V2.6 主打的多 harness RL 混合的是四个基于同一
  极简循环改出来的自定义轻量 mini-harness，因为完整生产级 harness 的 safeguard prompt 与固定工作流会
  干扰信用归因。这里的 `codex-agent` 与 `cc-agent` 是 mimoagent 对齐 Codex / Claude Code 工具面的白盒
  `DefaultAgent` 循环，不是套壳 Codex CLI 或 Claude Code CLI 二进制；它们比生产 CLI 更接近轻量白盒循环，
  但相比单 harness RL 仍多一层工具协议方差。做消融时可把 `mix` 固定为单一值以便干净对比。`consumers/`
  下的外部 CLI 仍只是已部署 endpoint 的下游客户端，不是训练 harness。

## staleness=4 的异步部分 rollout GRPO

`rtlcodingagent/train/configs/grpo.yaml` 面向 XiaomiMiMo/verl fork（`mimo-oss` 分支，带 TransferQueue 的
v1 trainer），启用了 MiMo-V2.6 的异步部分 rollout 栈：

- `actor_rollout_ref.rollout.mode: async`，配 `agent.max_turns: 6`、`calculate_log_probs: true`：策略更新
  期间 rollout 生成保持在途，不必每轮同步排空整个 batch，多轮未完成 episode 在权重同步后续跑（partial rollout）。
- `trainer.use_v1: true`、`trainer.v1.trainer_mode: colocate_async`、
  `trainer.v1.colocate_async.num_warmup_batches: 1`，以及 `trainer.v1.sampler.max_off_policy_threshold: 4` 与
  `max_off_policy_strategy: drop`：限制一个 prompt 组最多跨几个模型版本。论文主 RL 用 staleness 4；MiMo
  开源的 code recipe `train.yaml` 用的是 2，所以 4 更激进、更能掩盖 EDA 仿真长尾。超龄组被直接驱逐
  （`drop`）而不是阻塞训练（`wait`）。`transfer_queue.enable: true` 负责异步样本流转。
- 复用推理 logprobs：`actor.use_rollout_log_probs: true` 直接复用 rollout 引擎在生成时记录的 token
  logprobs（`mu_old`），不为续跑的部分轨迹重算 `mu`；配 `loss_agg_mode: prompt-mean`、`use_kl_loss: false`
  （`kl_ctrl.kl_coef: 0.001` 仅在变体另开参考模型 KL 时生效）。
- 过滤零信息量组：`algorithm.filter_groups.enable: true`（`metric: reward`、`max_inflight_gen_batches: 2`）
  过滤全对/全错导致 GRPO advantage 为 0 的组（对应论文 6.3 节 dynamic sampling）。
- MiMo verl 的 reward 接线：顶层 `reward.custom_reward_function.path` / `.name` 指向
  `rtlcodingagent/train/reward.py:compute_score`（是 `reward` 而非旧版 `reward_model`），从 `ground_truth`
  （参考 TB）与 `extra_info.instance_json`（`top`、`ppa`）取任务信息，从 `solution_str` 提取 RTL。启动用
  Hydra 参数：`python -m verl.trainer.main_ppo --config-path <abs_dir> --config-name grpo`（即 `make train-grpo`），
  该 fork 的 `main_ppo` 不吃 `--config`。

要不要上 staleness 4？建议：**在多卡集群上作为主默认目标开启**，因为 RTL 仿真加 6 轮工具循环长尾很重，
带 staleness 上限的异步重叠能显著提升 GPU 利用率，同时把 off-policy 程度钉在上界内。需要说明与盯住的代价：

1. staleness 带来 off-policyness：verl replay buffer 按模型步数衡量（`global_steps - prompt_global_steps + 1 > threshold`
   即驱逐）。dashboard 上盯 `partial/avg_staleness` 与 `partial/{0..7}/frac` 分布桶。
2. 部分 rollout 重启偏置（论文 5.5 节）：被打断再续跑的轨迹可能让训练偏向更短的序列，部分重建 KV cache
   还要付出 re-prefill 开销，旧 KV 块也会占用 rollout 显存。需同步观察 `ctx_response_length/mean`、
   `train_infer_diff/new_infer/kl` 与 vLLM KV 占用。
3. verl 里有两套不同的异步栈：这里用的 `trainer.v1.trainer_mode: colocate_async` +
   `trainer.v1.sampler.max_off_policy_threshold`（MiMo recipe 路线）与另一套实验性的 `fully_async_policy`
   配置（`async_training.partial_rollout: True`、按比例的小数 `async_training.staleness_threshold`、
   `trigger_parameter_sync_step`）不是同一套。不要把两套 key 混写进同一个 YAML。
4. reward 侧 Pushgateway 不可达不会中断训练（`reward.py` 捕获 `OSError`），因此离线或本机原生沙盒环境
   没有起 Prometheus Pushgateway 也能正常算分。

## 其他值得借鉴的 MiMo / CodeMidas 技术

按优先级整理（以下是参考与后续路线，不代表全部已在默认代码开启）：

1. 隐藏验证器 + 干净容器任务门（CodeMidas，arXiv:2609.22068）：从 RTL 代码本身生成题面、环境与隐藏验证器；
   测试同时对照题面与参考 RTL 构建并剔除过严断言；在全新容器中反复验证“初始/带错代码必须失败、参考解
   必须全过”；rollout 后抽查答案泄漏/作弊与测试对齐。我们已做到默认隐藏参考 TB（`EXPOSE_TESTBENCH=0`）与
   双仿真校验，后续可补多容器全新环境门与 rollout 后泄漏探针。CodeMidas 同样只保留有对有错的混合结果题
   （与我们的 medium 区间和 `filter_groups` 一致），并使用二元测试 reward 配 `norm_adv_by_std_in_grpo: false`
   的 GRPO（值得与我们的递进稠密 reward 做一次消融对比）。
2. Rubric 门控 reward（GRS，论文 4.3.1 节）：乘性 `R = R_test * S_sol * S_beh`，让过程/规范分绝不能拯救功能
   仿真失败的 RTL。我们的阶梯已把 PPA 和 KL 门控在编译/仿真通过之后；下一步可加代码规范乘子（可综合、
   无 latch、无硬编码测试向量等）。
3. 组内 advantage 重校准（GAR，论文 4.3.2 节）：grader 模型看同一 prompt 下好坏混合的一组 rollout，标出疑似
   作弊并清零其 reward，再按守恒系数重缩放 advantage（`λ = Σ A_j / Σ f_j A_j`）以免污染组基线；grader 输出
   异常时回退原 advantage。配合论文 4.2 节反作弊纪律：F2P / P2P 双测试集、多次重跑（如 8 次）、打分前清理
   构建产物、Hack Agent 主动探测，以及 mimoagent 上游自带的 `antihack` 配置（本仓库默认关，需要时开启；
   论文在线作弊 reward 清零占比也控制在较小范围，避免过度压制探索）。
4. 组相对长度惩罚与段级惩罚（论文 4.3.3 节）：按同组通过样本的长度分位数而非全局绝对长度惩罚冗长输出，
   并以段为单位选择 `mask`、advantage shaping 或 `monitor`。对 6 轮 RTL 调试中反复粘贴大段编译日志很有用。
5. Dynamic Sampling / Sample Mixer 与监控指标（论文 6.3 节、RL dashboard）：在 `filter_groups` 之外，MiMo
   用自适应 rollout 并发与样本回放稳定 batch 构成。建议对齐的看板指标包括 `dynsam/avg@n`、
   `dynsam/passrate/zero`、`dynsam/passrate/one`、`partial/avg_staleness`、`partial/{0..7}/frac`、
   `critic/rewards/mean`、`actor/entropy_loss`、`actor/pg_clipfrac`、`train_infer_diff/new_infer/kl`、
   `ctx_response_length/mean` 以及逐 harness 的
   `train/harness/<id>/training/{rollouts,trained_rollout_share,advantage_mean,positive_adv_rate}`。注意
   `trained_rollout_share` 是训练 batch 中该 harness 的样本/梯度占比，不是基准通过率。
6. MOPD2（论文 5.6 节）：把完整 rollout 的多教师 OPD 与 assistant 轮边界的单轮前缀条件 OPD 结合；在我们的
   项目里严格放在 RL 之后、用于合并独立领域专家，继续遵循 `MOPD_ENABLED` 默认关闭的策略。
7. MiMo-V2.6-RL-oss 环境契约：7,684 条 Apache-2.0 数据覆盖 code / cyber / general / webdev / music（无 RTL
   子集）；我们复用其完全一致的 6 列 parquet 契约与规则验证器风格，并保持 `anti_hack_cleanup: true`，不把
   非 RTL 任务混进 RTL 中等题池。

## MiMo 团队组件

凡是 MiMo 团队为这个阶段开源了组件，RTL Coding Agent 就用它：

| 阶段 | 组件 | 来源 |
|---|---|---|
| 学生基座（默认）+ 扩展线备选 | `Qwen/Qwen3.5-9B`（默认）；MiMo-V2.6-Flash / Pro（可选扩展线） | `docs/model-selection.zh.md` |
| RL 训练 | verl fork | [github.com/XiaomiMiMo/verl](https://github.com/XiaomiMiMo/verl) |
| rollout harness | mimoagent 的 `mimocode-agent` / `codex-agent` / `cc-agent`（`mimo-oss` 分支） | [github.com/XiaomiMiMo/mimoagent](https://github.com/XiaomiMiMo/mimoagent) |
| RL 任务/环境契约 | MiMo-V2.6-RL-oss | [HF 数据集](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss) |
| 环境镜像 | `xiaomimimo/mimo-v2.6-rl-oss` | [Docker Hub](https://hub.docker.com/r/xiaomimimo/mimo-v2.6-rl-oss) |

范围边界：MiMo-V2.6-RL-oss 没有 RTL 任务——我们借它的行 schema、逐实例 Docker 契约与
验证器纪律，不借它的数据，RTL 镜像带自己的预处理。按所提供的配置保持
`anti_hack_cleanup: true`（数据集 2026-10-19 更新）：开源镜像已内置防作弊预处理，
我们的漏斗与 `docs/safety-playbook.zh.md` 在 RTL 一侧守住等价规则。

## 教师选择

| 教师 | 许可证 / 条款 | 角色 |
|---|---|---|
| 阿里云百炼 `qwen4-max`（主）、`qwen3.7-plus`（备） | 百炼 API 服务条款；用户提供 `DASHSCOPE_API_KEY` | 默认 Pass@8 难题教师 SFT 轨迹，开启 `enable_thinking`（`rtlcodingagent/data/teacher_sft.py`，`HARD_TEACHER_MODELS`）；只保留双仿真验证通过的轨迹 |
| `Qwen/Qwen3-Coder-480B-A35B-Instruct` | Apache-2.0 | RTL spec/TB 生成与领域教师备选 |
| `deepseek-ai/DeepSeek-R1-0528` | MIT | CoT 推理教师消融备选 |
| `XiaomiMiMo/MiMo-V2.6-Pro` | MIT | 可选扩展线教师 / RL 后 MOPD 领域专家 |
| 闭源 GPT / Claude / Gemini frontier | API 条款 | 默认排除出训练监督（见 `docs/model-selection.zh.md`） |

百炼教师经 OpenAI 兼容 endpoint 调用（`cloud_base_url()`，默认 `https://dashscope.aliyuncs.com/compatible-mode/v1`，可用 `DASHSCOPE_COMPATIBLE_BASE_URL` 覆盖），Qwen 模型用请求顶层 `extra_body={"enable_thinking": True}` 开启思考。`DASHSCOPE_API_KEY` 填在仓库根目录 `.env` 的 `DASHSCOPE_API_KEY=`（已被 gitignore，绝不提交）或在 shell
中 export（shell 值优先）。`make` 会 include `.env`；直接跑 `python -m ...` 时 `rtlcodingagent/env_utils.py`
的 `env_value` 也会读取 `.env`。测试可用 `RTLCODINGAGENT_DOTENV` 指定其它 `.env` 路径。

Pro 与 Flash 是同家族兄弟而非官方父子蒸馏血缘（见 `docs/model-selection.zh.md`）；Pro -> Flash
自蒸馏是我们的后训练选择，权重与输出在 MIT 下均合规。

## 服务模式

1. **远程教师 logprobs（RL 后可选 MOPD 的服务方式）**：教师独立 vLLM endpoint（`OPD_TEACHER_BASE_URL`，
   `:8001`）；`prompt_logprobs=0` 返回每个实际 prompt token 的 logprob，教师无需生成即可为
   学生续接打分。kickoff 时 pin 的注意事项：学生 rollout 与教师打分 prompt 之间的
   chat-template/tokenizer 对齐；top-k 截断意味着这是采样式反向 KL 估计，而非全词表精确 KL。
2. **同机全 logits GKD（smoke profile）**：教师与学生可同机时（例如经 tokenizer 一致性校验的 Qwen3.5 教师 / Qwen3.5-9B 学生对），
   用全词表精确 token 级 KL/JSD（TRL `GKDTrainer` 风格）。无截断、无模板失配。

多轮扩展（MOPD2 风格，规划中）：对 TIR 轨迹，每个 assistant 轮次边界给出一个历史前缀；学生
从该前缀重新生成一轮，由教师打分。这恰好在结果 reward 最难设计之处（长工具使用链）提供稠密
监督。

## 云上 OPD / MOPD 计划（可选，默认不进主流程）

以下路线只服务于可选的 RL 后 OPD/MOPD（或本地 OPSD 诊断），不属于默认 `SFT -> RL` 主流程。
保留两套云上路线；先试 PyTRIO，阿里云百炼作为后备。两条路线使用同一份已验证 RTL prompt
池，并按同一 held-out 评测门判定。

进度快照：

- 离线数据流：16 条自包含 RTL 任务（10 条单模块、6 条多模块）已走通完整流程，16/16 通过
  Icarus + Verilator 双仿真验证，划分为 13 train / 2 val / 1 test；在连接学生 endpoint 跑
  `grade_difficulty` 前，16 条记录的 `difficulty` 均为 `unrated`。已记录的本地 Pass@2 运行
  在 13 条 train 任务上通过 22/26 次（10 易、2 中、1 难）。**那次 Pass@2 测的是教师模型而非学生**：
  它只保留为教师 rollout 拒绝采样统计与一份历史本地 SFT 视图（35 行 = 13 条 plain + 22 条教师轨迹），
  绝不作为学生难度。`build_rl_task_pool.py` 只按学生成绩收中等题（`RL_MEDIUM_ONLY=1`，只读
  `task_grades.json`）并让 `agent_name` 在三个 harness 间轮转后，当前未做学生分级的 RL 池为 0 行
  （Parquet 与 ms-swift JSONL 均保留合法 schema），`teacher_sft.py` 的 `hard_train_tasks` 也为 0。
  起好学生 endpoint 并跑 `make grade-difficulty`（按 `DIFFICULTY_SAMPLES`，`.env` 为 Pass@3）或 `make grade-difficulty-local`（Pass@2）后，
  中等题 RL 行与难题教师 SFT 才会从 `task_grades.json` 填充。正式主流程按 Pass@8 难题走 `teacher_sft.py`。
- 本地训练：此前的一次单步 OPSD smoke 是在缓存的
  `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` MLX 模型上测得的（下述实测数字来自该次
  运行）。`opsd_local.py` 现默认模型已改为 `mlx-community/Qwen3.5-9B-4bit`（`OPSD_MODEL`），
  尚未在本机重测；完整的 SFT、RLVR 或 MOPD 训练也尚未运行。CPU smoke、lint、类型检查和
  单元测试通过。
- 本地 OPSD：`rtlcodingagent/train/opsd_local.py` 用同一个初始模型作为学生和固定特权
  教师。本机为 Apple M5（10 个 CPU 核、10 核集成 Apple GPU、24 GB 统一内存；没有独立
  NVIDIA GPU）。单步 smoke 在任务 `sc-10` 上采样 24 个 completion token，平均反向 KL
  `0.5257`、loss `0.2629`、单步耗时 `0.929 s`、含模型加载总耗时 `81.76 s`、峰值内存
  `5.081 GB`。报告位于 `artifacts/opd/local/opsd_report.json`，LoRA 适配器位于
  `artifacts/opd/local/adapter.safetensors`。
- PyTRIO：`pytrio-skill`、`pytrio==0.2.13` 与 `swanlab==0.10.7` 已安装到 `.venv`；
  工作区认证尚未完成（`trio status` 提示需要 `trio login` 或 `PYTRIO_API_KEY`）。
- 百炼：模板与校验脚本已配置在 `rtlcodingagent/train/configs/bailian_opd.yaml` 和
  `rtlcodingagent/train/bailian_opd.py`；`make bailian-opd-plan` 校验通过。
  `DASHSCOPE_API_KEY` 在运行时从环境变量或本地 `.env` 读取；尚未提交任何云上 OPD/MOPD 任务。

路线 1：PyTRIO（先试）

1. 用 `trio login` 或 `PYTRIO_API_KEY` 认证，`trio status` 确认工作区，并列出可用教师/学生
   模型；选择 tokenizer 与 chat template 一致的模型对。
2. 若启用可选 RL 后 MOPD（默认关闭），复用 `artifacts/rl/train.parquet` 的 prompt 作为 MOPD 数据流。val/test 不参与训练，输入
   为 prompt-only，由学生在线采样。
3. 为 `rtlcodingagent/train/on_policy_distillation.py` 增加 PyTRIO 适配器（或新增同目录
   脚本），使用 `trio.ServiceClient()`、学生 `TrainingClient`、学生 sampler 和教师
   `SamplingClient`。
4. 每步：学生采样 completion 并保留 old logprobs；教师对
   `prompt_tokens + completion_tokens` 计算 logprob；只取 completion 区间对齐；计算
   `reverse_kl = student_logprob - teacher_logprob` 与
   `advantage = -kl_penalty_coef * reverse_kl`；用 `loss_fn="importance_sampling"` 训练；
   用 `save_weights_for_sampler()` 保存 sampler 权重。
5. 向 SwanLab 记录 `opd/reverse_kl_mean`、`opd/reverse_kl_std`、completion 长度/token
   吞吐和 trainer 指标。
6. 先在 train split 上跑小规模 smoke。验收：教师与学生 tokenizer 对齐检查通过；reverse
   KL 有限且已记录；sampler 权重保存成功；`make eval` 在 val/test 上记录基线且无回退；
   训练数据不包含 val/test。
7. 回退条件：认证、兼容模型、配额或 OPD API 阻塞 smoke 时，在不改数据集和评测门的前提下
   切到路线 2。

本地 OPSD 说明：

- 本机硬件核对：当前工作区为 Apple M5，10 个 CPU 核、10 核集成 Apple GPU、24 GB 统一
  内存（`sysctl hw.memsize` = 25769803776 字节）。不是 10 张独立 GPU，也没有 NVIDIA 显存。
  9B 4bit 模型可以放入 24 GB 统一内存，因此本地 smoke 使用单模型 OPSD，而不是同时部署学生和
  教师两个服务。
- 目标：学生只根据题目 prompt 采样 completion；教师通过包含 SFT 参考 RTL 的特权 prompt
  对同一批 completion token 打分；计算 `reverse_kl = student_logprob - teacher_logprob`，
  令 `advantage = -kl_coef * reverse_kl`，再用 completion-only 的 importance-sampling
  loss 更新 LoRA。这是 sampled-token 反向 KL，不是全词表 JSD。
- 运行：`make train-opsd-local` 读取 `artifacts/rl/train.parquet` 与
  `artifacts/sft/train.jsonl`，按精确 user 内容将 RL 中等题 prompt 与匹配的 plain SFT 行配对
  （当前只含中等题的 RL 池对应 2 对），并将 smoke 限制为 1 个任务、1 步、24 个 completion
  token、4 层 LoRA（rank 8）。仓库本地 `opsd_report.json` 记录的是此前在
  `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` 上的实测结果。dashboard 的
  TRAINING 页签读取该报告；DATA 页签读取本轮本地数据产物，而不是参考规模规划值。
- 范围限制：本地 smoke 验证采样、教师对齐、反向 KL advantage、梯度更新和适配器保存；
  尚未包含 verifier reward、held-out 评测、多步训练或第二个教师 checkpoint。

路线 2：阿里云百炼 OPD（后试）

1. 配置 DashScope 凭据与百炼访问权限；确认同一模型家族、tokenizer 对齐的教师/学生模型。
   教师必须是百炼模型 ID，而非 HuggingFace 权重路径，且强于学生。
2. 用 `make bailian-opd-plan` 解析并校验仓库模板；通过 Python SDK `AgenticRL().run(...)`、
   YAML，或 `make bailian-opd-submit` / `dashscope rl jobs create --config config.yaml`
   提交。设置 `teacher_model` 启用 OPD；`training.type` 选择全参 `pg_opd` 或
   `pg_opd_lora`。模板为纯 Model OPD 保留 `functions: null`，仅在 `pg_opd_lora` 时把
   LoRA 字段放在 `training.hyper_parameters` 下，切换到 `pg_opd` 时移除这些字段。
   `make bailian-opd-submit` 需要 `DASHSCOPE_API_KEY` 和 `dashscope` CLI；密钥只保留在
   本地 shell/.env，不写入解析后的 YAML。
3. 先用同一 prompt 池跑纯 Model OPD（`functions=None`）；如需工具使用监督，再评估用
   Function Compute 自定义 Rollout 和/或 Reward 组件的 Agentic OPD。
4. 记录约束：OPD 模式不消费 `kl_loss_coef`；从保存的 checkpoint 继续训练目前需要客户经理
   开通。
5. 验收与路线 1 对齐：smoke 任务完成、蒸馏指标可见、held-out 评测门运行成功，并在放大前
   与 PyTRIO 比较成本和指标。

选择规则：两条路线保持同一 RL pool、教师/学生家族约束与评测门；选择先完成干净 smoke 且在
同预算内取得可测 held-out 提升的路线。

## 数据、算力、telemetry

- 不需要新语料：RL 后可选 MOPD 复用 RL pool prompts（`artifacts/rl/*.parquet` 的中等题）或各
  领域专家的 prompt 池。学生在线生成，教师只打分。
- 教师服务：Pro（42B 激活）约 16x H100，或 MXFP4 下 8x H100；Qwen3-Coder-480B（A35B）约
  8x H100。一轮 OPD 约 1-2k H100 小时；KL 路径不需要仿真器，故单位监督 token 成本低于
  RLVR；结果项仍支付门控验证成本。
- `make opd-audit`（`python -m rtlcodingagent.train.on_policy_distillation`）采样学生 rollout，测量对教师的平均反向 KL，写
  `artifacts/opd/audit.parquet`。在 RL 之后、MOPD 之前运行：差距大 -> 可用 MOPD 合并教师能力；
  差距小 -> 直接保留 RL checkpoint，跳过 MOPD（默认行为）。
- 每条打分 rollout 产生 `opd` span（teacher、mean_reverse_kl、gate、reward）进入 trace
  store；KL 曲线与门通过率与其他 reward span 一样是看板/Alertmanager 输入
  （`docs/ops-runbook.zh.md`）。

## 消融矩阵

默认 `SFT -> RL` 对比 SFT-only 基线与可选 `SFT -> RL + MOPD`（`MOPD_ENABLED=true make train-mopd`），
全部在同一数据、同一组绑定 harness 组合（另设固定 `mimocode-agent` 单 harness 对照组以分离混合效应）
与 eval gate 上。SFT 数据消融对比学生分级 Pass@8 难题云端教师轨迹（默认 `SFT_DATA_MODE=teacher-hard`）
与本地 Pass@2 视图（`SFT_DATA_MODE=local-pass2`，plain + 拒绝采样轨迹），或从训练集中移除教师轨迹。
RL 只用学生分级的 medium 桶任务，每次运行内部严格按组绑定 harness。
RL 行另做 reward 形状消融：递进稠密阶梯（默认）vs 稀疏二值门控 vs 关 PPA，同数据同预算
（`docs/reward-design.zh.md`）。
晋升规则不变：任何目标或教师更换必须重跑 `make eval` 并优于记录基线（`rtlcodingagent/eval/pass_at_k_reporter.py`）。