# 教程

本指南按顺序走完整个生命周期。每一步给出命令、产物、以及进入下一步前的检查点。全程支持
两种硬件 profile：

| Profile | 硬件 | 用途 |
|---|---|---|
| smoke | 单节点 1-8 卡（24 GB+）、Docker | 开发、调试、小语料、单机脚本 |
| production | Flash：2 节点 x 8 H100-80G；Pro：8 节点 x 8 H100-80G；Ray 集群 + 沙盒池 | 正式训练 |

全程不需要商业 EDA license。

## 0. 前置条件

- Python 3.12+、Docker（compose v2）、git。
- 仅生产需要：Kubernetes + KubeRay，或一组免密 SSH 的虚拟机与共享文件系统（NFS/Lustre）
  存放 `artifacts/`。
- PPA 的 liberty 文件：把 `nangate45/typical.lib`（可选 sky130）放到 `rtlcodingagent/sandbox/pdk/`，见
  `rtlcodingagent/sandbox/pdk/README.md`。缺文件时 `/ppa` 不可用；reward 阶梯仍可在 `REWARD_USE_PPA=0`
  下工作。

```bash
git clone https://github.com/jerrylitech/RTLCodingAgent.git && cd RTLCodingAgent
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

检查：`python -c "import ray, verl"` 需另装 verl（`pip install verl`）后才成功，repo 在
kickoff 钉版本。`make test` 跑纯单元测试（reward 阶梯、OPD 数学、schema），不需要 GPU
与网络。

## 1. 沙盒：构建与扩缩

```bash
make sandbox-build                 # rtlcodingagent/sim:0.1
SANDBOX_REPLICAS=4 make sandbox-up # 副本池，宿主端口 8080-8083
curl -s localhost:8080/healthz     # {"ok":true}
```

单机 smoke 替代：`docker run -p 8080:8080 -p 9100:9100 rtlcodingagent/sim:0.1`。

免 Docker（本机原生 EDA 工具）：`make sandbox-local` 在 `127.0.0.1:8080`（可用 `LOCAL_SANDBOX_PORT`
覆盖）启动同一套 FastAPI 沙盒，`PATH` 前置 `.venv/bin`（cocotb）与 `LOCAL_EDA_BIN`（默认
`$(HOME)/homebrew/bin`，本机 `iverilog`、`verilator`、`yosys`、`sta` 就在这里；若装在 Apple Silicon
标准 Homebrew 路径可改成 `/opt/homebrew/bin`）。`SANDBOX_PROM_PORT`（默认 `9100`）可避开端口冲突，
Prometheus Pushgateway 不在线也不会让 reward 报错。`curl -s localhost:8080/healthz` 返回 `{"ok":true}`。

检查：`curl -s localhost:8080/compile -H 'content-type: application/json' -d
'{"sources":{"dut.v":"module dut(input clk, output reg q); always @(posedge clk) q <= 1; endmodule"}}'`
返回 `"ok": true` 且带 `parse_ok/elab_ok` 字段。后续所有阶段都要导出池子地址：

```bash
export SANDBOX_URLS=http://localhost:8080,http://localhost:8081,http://localhost:8082,http://localhost:8083
```

## 2. 先起遥测

```bash
make telemetry-up   # collector:4318、Prometheus:9090、pushgateway:9091、Grafana:3000
```

打开 Grafana（admin/admin），dashboard "rtlcodingagent"。Prometheus targets 应显示 vLLM（服务
起来后）、沙盒副本（9100/9110-9113）、harness exporter、pushgateway。告警在
`rtlcodingagent/telemetry/alerts.yml`：sim p95、超时率、双仿真分歧、rollout 吞吐。

检查：`curl -s localhost:9090/api/v1/targets | jq '.data.activeTargets[].health'`。

## 3. 数据漏斗

Smoke（单机、小切片）：

```bash
make data   # ingest -> normalize -> dedup -> annotate -> align -> verify -> split -> SFT 视图
```

云端教师使用阿里云百炼（DashScope），配置在仓库根目录 `.env`（从 `.env.example` 复制；`make`
目标与直接 `python -m` 都会经 `env_utils` 读取）：`DASHSCOPE_COMPATIBLE_BASE_URL`（含 `/v1` 的
OpenAI 兼容 base URL）、`DASHSCOPE_API_KEY` 与 `HARD_TEACHER_MODELS`（`qwen4-max,qwen3.7-plus`）。
标注与 SFT 视图教师默认取 `HARD_TEACHER_MODELS` 第一个模型，可用 `TEACHER_MODEL` 覆盖。可选
`TEACHER_EXTRA_BODY`（JSON）传额外请求字段，例如非思考标注可设
`TEACHER_EXTRA_BODY='{"enable_thinking":false}'`。在 shell 中导出的同名变量优先于 `.env`。
`make data-ray` 提交远端 job，需要通过 Ray job 运行时环境传入 `DASHSCOPE_COMPATIBLE_BASE_URL`
与 `DASHSCOPE_API_KEY`。

生产（Ray 集群）：

```bash
make cluster-up                                  # 或在每台 VM 上跑 deploy/ray/node.sh
export RAY_ADDRESS=http://<head>:8265
export DASHSCOPE_COMPATIBLE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
make data-ray                                    # ray job submit -m rtlcodingagent.data.ray_data_funnel
ray job list --address "$RAY_ADDRESS"            # 观察状态
```

可调项：`RAY_CONCURRENCY_NORMALIZE/DEDUP/ANNOTATE/VERIFY`、`RAY_DATA_IN`。两条路径都写同一
份 `artifacts/verified.jsonl` 契约，随后 `split` 写出共享的 `artifacts/splits/manifest.json`
与 `artifacts/sft/{train,val,test}.jsonl`；`make data` 还会构建蒸馏 SFT 视图
随后运行 Pass@8 难度分级（`grade_difficulty`：每题 `temperature=0.8`、`top_p=0.8` 采样 8 次；
通过率 0.25-0.75 为中等题进 RL，<0.25 为难题进云端教师 SFT，>0.75 为易题直接舍弃），用阿里云百炼
教师生成难题轨迹（`teacher_sft`，读取 `.env` 中的 `DASHSCOPE_API_KEY`），组装默认 SFT 训练集
（`SFT_DATA_MODE=teacher-hard`），并从 train 划分构建只含学生中等题、`agent_name` 在 `mimocode-agent`、
`codex-agent`、`cc-agent` 间轮转（组绑定）的 `artifacts/rl/*.parquet`。分级需要第 4 步的学生 endpoint
在线；没有 `task_grades.json` 时学生难度不存在，中等题 RL 池为 0 行。本地 test 保持 Pass@2（`make grade-difficulty-local` 或
`DIFFICULTY_LOCAL_TEST=1`：2 次易、1 次中、0 次难）。仓库 `.env` 当前设 `DIFFICULTY_SAMPLES=3`
（本地 test 按 Pass@3 分级：0/3 难、1-2/3 中、3/3 易），不设该变量时代码默认 Pass@8。
划分与复用规则见 `docs/data-splits.zh.md`。

检查：`make dashboard` → Data funnel 页显示逐 stage kept/dropped；分歧计数为 0 或有解释。
单位口径见 `docs/scale-and-units.zh.md`。

## 4. 起学生 endpoint

```bash
# smoke：单卡
bash rtlcodingagent/serve/launch_vllm.sh
# Qwen3.5-9B 双卡：稠密模型只做张量并行，不开专家并行
TENSOR_PARALLEL_SIZE=2 bash rtlcodingagent/serve/launch_vllm.sh
# 可选 MoE 扩展线（MiMo-V2.6-Pro）：开专家并行
MODEL=XiaomiMiMo/MiMo-V2.6-Pro TENSOR_PARALLEL_SIZE=8 ENABLE_EXPERT_PARALLEL=1 bash rtlcodingagent/serve/launch_vllm.sh
```

`launch_vllm.sh` 默认 `MODEL=Qwen/Qwen3.5-9B`，带 `--reasoning-parser qwen3` 与
`--language-model-only`（设 `LANGUAGE_MODEL_ONLY=0` 可关后者）。思考 rollout 在客户端传
`chat_template_kwargs: {"enable_thinking": true}`（百炼云端教师用请求顶层 `enable_thinking: true`）。
RL 前先安装 `mimo-oss` 分支的 rollout harness：

```bash
pip install 'git+https://github.com/XiaomiMiMo/mimoagent.git@mimo-oss'
```

检查：

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model":"Qwen/Qwen3.5-9B",
  "messages":[{"role":"user","content":"Write a Verilog 2-to-1 mux."}]}'
```

Pass@8 分级经 `STUDENT_BASE_URL` 调同一 endpoint（`STUDENT_API_KEY` 默认 `local`、`STUDENT_MODEL`
默认 `Qwen/Qwen3.5-9B`；`make grade-difficulty`，本地测试 `make grade-difficulty-local`）。分级结果写入
`artifacts/difficulty/task_grades.json`，分级后重跑 `python -m rtlcodingagent.data.build_rl_task_pool`
（或 `make data`）重建 RL 池。`trajectory_stats.json` 里的历史教师 Pass@2 统计不算学生难度。独立示例任务 `data/examples/example/task.json`
（`role: "example"`）用 `python -m rtlcodingagent.data.grade_difficulty --example` 单独验证，不进
train/val/test 划分。

同一 endpoint 服务 rollout、评测与外部消费者（`consumers/`：Pi、Codex、Claude Code、
MiMo Code 与 DeepSeek Harness 演示）。

## 5. SFT（难题云端教师轨迹）

在仓库根目录 `.env` 的 `DASHSCOPE_API_KEY=` 后填入 key（已 gitignore，绝不提交）或在 shell export
（shell 优先）；`make` 和直接 `python -m`（`env_utils.env_value`）都会读 `.env`。endpoint 默认
`DASHSCOPE_COMPATIBLE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`。`teacher_sft.py` 调阿里云百炼 OpenAI 兼容
endpoint 并为 `HARD_TEACHER_MODELS`（默认 `qwen4-max`，回退 `qwen3.7-plus`）开启 `enable_thinking`，
只保留最终 RTL 通过 Icarus 与 Verilator 双仿真的轨迹；所有教师都解不出的题记入 `dropped_ids` 丢弃。

```bash
make teacher-sft-plan   # 离线 dry-run：打印教师列表、endpoint、难题 train 任务数
make data               # 漏斗 + Pass@8 分级 + teacher_sft + 只含中等题的 RL 池
# 或在分级完成后单独生成教师轨迹：
# make teacher-sft

make train-sft          # Qwen/Qwen3.5-9B 4-bit QLoRA（ms-swift）-> artifacts/ckpt/sft-qlora
make sft-merge          # LoRA 合并为 bf16 -> artifacts/ckpt/sft（RL 的输入模型）
make ray-sft            # 可选：把 swift_sft.sh 作为 Ray job 提交
```

默认 SFT 输入是 `SFT_DATA_MODE=teacher-hard` 下的 `artifacts/sft/teacher_hard/train.jsonl`
（assistant 消息把思考放在 `reasoning_content`、最终 RTL 放在 `content`）。若尚未生成教师轨迹，
`build_sft_train_set.py` 会给出警告并回退到本地 Pass@2 视图；显式指定 `SFT_DATA_MODE=local-pass2`
则使用 `train.jsonl` + `trajectories/train.jsonl`。本地测试用 Pass@2（`DIFFICULTY_LOCAL_TEST=1`，
2 易 / 1 中 / 0 难）；正式主流程用 Pass@8（`temperature=0.8`、`top_p=0.8`，8 次对 2-6 次为中等题）。
全参 SFT 备选：`SFT_MODE=full MODEL=XiaomiMiMo/MiMo-V2.6-Pro bash rtlcodingagent/train/swift_sft.sh`
（ms-swift + ZeRO-3）。

检查：logger 中 loss 曲线正常；`make sft-merge` 后 `artifacts/ckpt/sft/config.json` 存在；RL 前先跑
50 prompt 的 eval 切片（第 8 步）。

## 6. 中等题 RL：GRPO / DAPO（组绑定混合 harness）

用 `make serve` 或 vLLM 脚本把 `artifacts/ckpt/sft` 起成服务，确认已有学生中等题分级（跑过
`make grade-difficulty` 或 `make grade-difficulty-local` 并重建 `build_rl_task_pool`），然后在学生
中等题上跑 GRPO 或 DAPO（`RL_MEDIUM_ONLY=1` 默认开启）。每条 RL 行带一个 `agent_name`，在
`mimocode-agent`、`codex-agent`、`cc-agent` 间轮转，verl 同一行的 `n` 次复制共享该 harness（组绑定混合）。
`harness_registry.py:run_episode` 调 mimoagent `mimo-oss` 分支的白盒 `MimocodeAgent` / `CodexAgent` /
`CCAgent` 循环。跑 `codex-agent` 时服务需支持 `/v1/responses`（Responses API）；默认 `CODEX_AGENT_PTC=0`
无需 `code-mode-host` 二进制。

`grpo.yaml` 使用 MiMo verl v1 的 staleness=4 异步部分 rollout：`rollout.mode: async`、
`trainer.v1.trainer_mode: colocate_async`、`trainer.v1.sampler.max_off_policy_threshold: 4` 配
`max_off_policy_strategy: drop`、`use_rollout_log_probs: true`、`loss_agg_mode: prompt-mean`、
`filter_groups.enable: true`，reward 走顶层 `reward.custom_reward_function` 指向 `reward.py:compute_score`。

```bash
make train-grpo      # staleness=4 异步 GRPO（组绑定混合 harness，中等题）
make train-dapo      # 异步、clip-high、filter_groups、overlong buffer
make train-grpo-pro  # Megatron 扩展线配置
# 或直接跑默认主流程：make train-pipeline（SFT -> sft-merge -> GRPO）
# 或提交集群：make ray-grpo / ray-dapo
```

不要把 `trainer.v1.sampler.max_off_policy_threshold` 与另一套实验性 `fully_async_policy`
（`async_training.partial_rollout` / 小数 `staleness_threshold`）的 key 混写。

Reward：语法 -> 功能 -> PPA 递进阶梯（`docs/reward-design.zh.md`）。旋钮：`REWARD_USE_PPA`、
`REWARD_W_SYN/_FUN/_PPA`。验证成本由层门控与 (code hash, constraints) 缓存约束；沙盒池规模要让
双仿真在 rollout 窗口内完成（`docs/distributed.zh.md` 规模估算）。

检查：reward 均值上升且 `disagree` 率 < 1%；组内 advantage 方差非零；staleness 有界（看
`partial/avg_staleness` 与 `max_off_policy_threshold: 4` 的驱逐情况），且 `ctx_response_length/mean`
未出现部分 rollout 重启导致的持续变短趋势。

## 7. RL 后可选 MOPD（默认关闭）

OPD 不在默认管线里。只有在 RL 之后训出了多个领域专家（例如不同 RL 专家 checkpoint）、需要把它们
合并进同一个学生模型时，才显式打开 MOPD：

```bash
# 若不用 API 教师，可在 :8001 起教师 endpoint，并把 OPD_TEACHER_MODEL 指向该模型
TENSOR_PARALLEL_SIZE=8 ENABLE_EXPERT_PARALLEL=1 bash rtlcodingagent/serve/launch_teacher.sh
export OPD_TEACHER_BASE_URL=http://localhost:8001/v1
make opd-audit                          # RL 后的 KL 差距检查 -> artifacts/opd/audit.parquet
MOPD_ENABLED=true make train-mopd       # 跑 opd.yaml（学生 model.path = artifacts/ckpt/rl）-> artifacts/ckpt/mopd
# 等价别名：MOPD_ENABLED=true make train-opd
# 不带 MOPD_ENABLED 直接 make train-mopd / make train-opd 只打印跳过说明并以 0 退出
```

`make opd-audit` 打印 `mean_reverse_kl`；接近零说明教师能提供的增量信号很小，应保持默认跳过 MOPD、
直接保留 RL checkpoint。MOPD 把稠密反向 KL reward 与门控结果 reward 结合
（`docs/training-objectives.zh.md`），每条打分的 rollout 产生 `opd` span（teacher、mean KL、stage、
reward）进入 trace store。百炼云端 OPD 模板（`bailian_opd.yaml`，`make bailian-opd-plan` /
`make bailian-opd-submit`）同样只用于显式要求的 RL 后任务，不进默认流程。

检查（开启 MOPD 时）：Grafana KL 面板下行；stage 分布从 `syntax` / `disagree` 移向
`sim_pass` / `ppa`。

## 8. 评测与发布门

```bash
make eval   # VerilogEval / RTLLM / CVDP 开源 split，pass@k reporter
```

reporter 相对 `artifacts/eval/baseline.json` 回退时非零退出。晋升规则：任何基座/教师/目标
更换必须重跑 `make eval` 并优于记录基线。

检查：`artifacts/eval/report.md` 的逐 stage 失败归因；只在刻意晋升后更新 baseline。

## 9. 运维：坏例闭环

```bash
make dashboard   # 漏斗 / eval 排行榜 / 坏例
```

坏例 = `gate NOT IN ('sim_pass','ppa')` 的 trace，按 stage 与来源聚类。每个聚类成为一个
issue（repro、trace id、stage、假设）；被接受的 issue 加数据规则与回归测试，然后重跑漏斗
与 eval gate。这就是从生产行为回流数据与训练配置的闭环（`docs/ops-runbook.zh.md`）。

## 10. 生产 checklist

- [ ] liberty 文件就位；在一个已知正确设计上 smoke 过 `/ppa`。
- [ ] `artifacts/` 在共享存储；checkpoint 目录对所有 rank 可写。
- [ ] 教师 API key / endpoint 秘密经 env 注入，绝不提交。
- [ ] 告警已路由（Alertmanager）；SLO 已评审（`docs/ops-runbook.zh.md`）。
- [ ] 回滚：保留上一 checkpoint 与上一 baseline.json；发布门阻断回退。
- [ ] Ray head GCS 容错开启（KubeRay），或 head 重启 runbook 已写明。

## 故障排查

| 症状 | 先查 | 修复 |
|---|---|---|
| `/compile` 总失败 | sources 混入 python TB？ | server 按扩展名过滤 HDL；你的适配器也要同样做 |
| sim p95 告警 | 池子规模 vs 语料长尾 | 扩副本；单任务 timeout 已约束落后者 |
| 分歧告警 | TB 语义漂移或 hacking | 隔离 TB、双仿真重验、查 trace |
| reward 卡在 0.0 或 0.1 | 一个或两个语法工具失败 | 修语法；两个工具都通过才进入 L1 |
| advantage 全零 | 全组同阶段失败 | 阶梯给部分分；仍为零说明任务太难——DAPO filter_groups |
| vLLM 启动 OOM | `MAX_MODEL_LEN` x 并发 | 降 len/utilization，加 TP |
| NCCL 挂起 | 网络 / 落后 rank | `NCCL_ASYNC_ERROR_HANDLING=1`，从 checkpoint 续跑 |
| Ray object store spill | batch 压力 | 提高 object_store_memory，降并发 |
| MOPD KL ~ 0（仅开启 MOPD 时） | 教师与 RL 后的学生太接近 | 跳过 MOPD（默认已关闭），保留 RL checkpoint |
| `/ppa` area = 0 | liberty 缺失或综合失败 | 读 `/ppa` log；liberty 放 `rtlcodingagent/sandbox/pdk/` |