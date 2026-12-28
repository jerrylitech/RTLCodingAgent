# Architecture

> 中文版: [architecture.zh.md](architecture.zh.md)

```mermaid
flowchart TB
    spec["spec pool"] --> rollout["rollout worker<br/>vLLM, OpenAI"]
    rollout --> harness["harness (Python)<br/>tool-call schema<br/>agent loop"]
    harness -->|"standardized tool returns"| sandbox["sandbox service<br/>Docker: Icarus,<br/>Verilator, cocotb,<br/>Yosys, OpenSTA"]
    sandbox -->|"reward"| trainer["verl trainer<br/>GRPO/DAPO<br/>SFT, opt. MOPD"]
    trainer --> rollout
    trainer --> ckptreg["checkpoint registry"]
    ckptreg --> gate["eval runner + gate"]
    sandbox -->|"spans/metrics/logs"| otel["OpenTelemetry collector"]
    otel --> obs["Prometheus / Grafana / trace store"]
    obs --> dash["dashboard (kanban) + bad-case mining"]
```

## Decoupling

- Rollout, verification and training are separate processes/hosts. The trainer never installs
  EDA tools; it calls the sandbox service over HTTP. This avoids simulator memory pressure on
  GPU nodes and lets sandbox capacity scale independently of GPU capacity.
- One vLLM endpoint serves rollout sampling, evaluation and external consumers. Weight sync
  between trainer and rollout follows verl's native mechanism (we track the MiMo team's
  [XiaomiMiMo/verl](https://github.com/XiaomiMiMo/verl) fork).
- The harness layer registers three white-box harnesses from mimoagent (`mimo-oss` branch) in
  `rtlcodingagent/harness/harness_registry.py`: `mimocode-agent`, `codex-agent` and `cc-agent`.
  `HARNESS_MIX` rotates `agent_name` per RL row, and verl repeats each row `n` times into one GRPO
  group, so a batch mixes harnesses while every training sample group is bound to one harness
  (MiMo-V2.6 paper section 6.2). Each harness runs in a per-episode workspace against the student
  OpenAI endpoint, then serializes final RTL and tool history into the same `EpisodeTrace` and
  `compute_reward` contract. Reference testbenches stay hidden from the agent by default
  (`EXPOSE_TESTBENCH=0`) and are only applied by reward grading. External command overrides
  `RTLCODINGAGENT_HARNESS_CMD_{MIMOCODE,CC,CODEX}_AGENT` exist for debugging.
- Default training is single-model SFT (hard-task cloud teacher traces) then RL (student-medium
  tasks on the three group-bound mixed harnesses). Optional post-RL MOPD (`MOPD_ENABLED=true make train-mopd`, **off by default**)
  adds a teacher endpoint (`OPD_TEACHER_BASE_URL`): the RL student rolls out on-policy, the teacher
  scores the student's tokens, and dense reverse-KL reward combines with the progressive outcome
  reward to merge capabilities (`docs/training-objectives.md`).

## Sync vs async rollout

- Sync (default): generate batch -> verify -> update. Strictly on-policy, stable; long-tail
  simulations are bounded by per-task timeouts and batch-level deadline.
- Async (default GRPO, `rtlcodingagent/train/configs/grpo.yaml`): MiMo verl v1 `colocate_async` with
  `rollout.mode: async` and `trainer.v1.sampler.max_off_policy_threshold: 4` (staleness bound 4),
  `max_off_policy_strategy: drop`, `use_rollout_log_probs: true` and `filter_groups` zero-advantage
  group filtering. `dapo.yaml` remains an alternative async config.
- EDA walltime spans seconds to minutes; timeouts, caching by (code hash, constraints) and
  the progressive reward (syntax -> function -> PPA) keeps verification cost bounded.
- Cluster topology: data on Ray Data, training on verl (XiaomiMiMo/verl; Ray + FSDP /
  Megatron), inference on vLLM (TP/PP/DP + EP), verification on a sandbox replica pool
  (`docs/distributed.md`).

## Trace store

Every completion produces a span tree: generate -> compile -> sim -> ppa -> reward. Spans are
exported via OTLP and batched to Parquet (`artifacts/traces/`) so failures can be mined with
SQL and fed back into data rules (see `docs/ops-runbook.md`).