
# 架构

```mermaid
flowchart TB
    spec["spec pool"] --> rollout["rollout worker<br/>vLLM, OpenAI"]
    rollout --> harness["harness (Python)<br/>tool-call schema<br/>agent loop"]
    harness -->|"标准化工具返回"| sandbox["sandbox service<br/>Docker: Icarus,<br/>Verilator, cocotb,<br/>Yosys, OpenSTA"]
    sandbox -->|"reward"| trainer["verl trainer<br/>GRPO/DAPO<br/>SFT, 可选 MOPD"]
    trainer --> rollout
    trainer --> ckptreg["checkpoint registry"]
    ckptreg --> gate["eval runner + gate"]
    sandbox -->|"spans/metrics/logs"| otel["OpenTelemetry collector"]
    otel --> obs["Prometheus / Grafana / trace store"]
    obs --> dash["dashboard (看板) + bad-case 挖掘"]
```

## 解耦

- rollout、验证、训练是独立进程/主机。训练机不安装 EDA 工具，通过 HTTP 调用沙盒服务：
  既避免仿真器挤占 GPU 节点内存，也让沙盒算力独立于 GPU 算力扩缩。
- 同一个 vLLM endpoint 服务 rollout 采样、评测与外部消费者；trainer 与 rollout 之间的
  权重同步走 verl 原生机制（我们跟的是 MiMo 团队的
  [XiaomiMiMo/verl](https://github.com/XiaomiMiMo/verl) fork）。
- harness 层注册三个来自 mimoagent（`mimo-oss` 分支）的白盒 harness（`rtlcodingagent/harness/harness_registry.py`）：
  `mimocode-agent`、`codex-agent`、`cc-agent`。`HARNESS_MIX` 按 RL 行轮转 `agent_name`，verl 把一行复制
  `n` 次组成一个 GRPO 组，因此同一 batch 混合多种 harness，而每个训练样本组只绑定一个 harness
  （MiMo-V2.6 论文 6.2 节）。各 harness 在每回合独立工作目录中运行，请求打到学生 OpenAI 兼容
  endpoint，最后把最终 RTL 与工具历史写进同一个 `EpisodeTrace` 和 `compute_reward` 契约。参考测试台
  默认对 agent 隐藏（`EXPOSE_TESTBENCH=0`），只在 reward 打分时注入。另保留调试用的外部命令覆盖
  `RTLCODINGAGENT_HARNESS_CMD_{MIMOCODE,CC,CODEX}_AGENT`。
- 默认训练是单模型 SFT（难题云端教师轨迹）后接 RL（三种组绑定混合 harness 上的学生中等题）。可选的 RL 后
  MOPD（`MOPD_ENABLED=true make train-mopd`，**默认关闭**）才会增加一个教师 endpoint
  （`OPD_TEACHER_BASE_URL`）：RL 学生 on-policy rollout，教师为学生 token 打分，稠密反向 KL
  reward 与递进结果 reward 合成，用于合并模型能力（`docs/training-objectives.zh.md`）。

## 同步与异步 rollout

- 同步（默认）：生成 batch -> 验证 -> 更新。严格 on-policy、稳定；长尾仿真由单任务 timeout
  与 batch 级 deadline 约束。
- 异步（默认 GRPO，`rtlcodingagent/train/configs/grpo.yaml`）：MiMo verl v1 `colocate_async` 配
  `rollout.mode: async`，`trainer.v1.sampler.max_off_policy_threshold: 4`（staleness 上界 4）、
  `max_off_policy_strategy: drop`、`use_rollout_log_probs: true`，并用 `filter_groups` 过滤零 advantage 组。
  `dapo.yaml` 保留为另一套异步备选配置。
- EDA 墙钟时间从秒级到分钟级；timeout、按 (code hash, constraints) 缓存、递进 reward
  （语法 -> 功能 -> PPA）共同控制验证成本。
- 集群拓扑：数据用 Ray Data，训练用 verl（XiaomiMiMo/verl；Ray + FSDP / Megatron），
  推理用 vLLM（TP/PP/DP + EP），验证用沙盒副本池（`docs/distributed.zh.md`）。

## Trace store

每个 completion 产生一棵 span 树：generate -> compile -> sim -> ppa -> reward。span 经 OTLP
导出并批量落 Parquet（`artifacts/traces/`），可用 SQL 挖掘失败案例并回流数据规则
（见 `docs/ops-runbook.md`）。