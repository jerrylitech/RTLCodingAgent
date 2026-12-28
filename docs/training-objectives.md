# Training objectives

> 中文版: [training-objectives.zh.md](training-objectives.zh.md)

## Default ladder: SFT -> RLVR (MOPD optional after RL)

The default pipeline is single-model training: SFT on cloud-teacher trajectories for student-hard
tasks, then RLVR on student-medium tasks with group-bound mixed harnesses (`mimocode-agent`,
`codex-agent`, `cc-agent`). OPD is not a middle rung
by default; it moves after RL as MOPD (multi-teacher on-policy distillation, model merging) and
is **off by default** (`MOPD_ENABLED=false`).

| Stage | Data distribution | Supervision | Density | Repo entry | Default |
|---|---|---|---|---|---|
| SFT (hard-task teacher trajectories) | static cloud-teacher trajectories on Pass@8-hard train tasks (tasks no teacher solves are dropped) | token cross-entropy on teacher `reasoning_content` + RTL | dense but off-policy | `make train-sft` (4-bit QLoRA on `Qwen/Qwen3.5-9B`) then `make sft-merge` | on |
| RLVR (GRPO / DAPO) | student's own rollouts on student-medium tasks via group-bound mixed harnesses | progressive syntax -> function -> PPA reward | dense per layer, one scalar per trajectory | `make train-grpo` / `make train-dapo` (or `make train-pipeline` for SFT -> merge -> GRPO) | on |
| MOPD (OPD after RL, model merge) | **student's own rollouts** on RL prompts after RL | teacher logprobs -> per-token reverse-KL reward + gated outcome reward | dense and on-policy | `MOPD_ENABLED=true make train-mopd` (`train-opd` aliases to it) | **off** |

Main difficulty grading (`make grade-difficulty`, `rtlcodingagent/data/grade_difficulty.py`)
samples each student task 8 times at `temperature=0.8`, `top_p=0.8` (Pass@8). Pass rate
`0.25-0.75` (2-6 of 8) is `medium` and goes to RL; rate `<0.25` (0-1 of 8) is `hard` and goes to
cloud teacher SFT; rate `>0.75` (7-8 of 8) is `easy` and is discarded (`difficulty_route` in
`rtlcodingagent/data/task_difficulty.py`). Local tests keep Pass@2 (`--local-test` or
`DIFFICULTY_LOCAL_TEST=1`): 2 passes easy, 1 medium, 0 hard. A standalone example asset lives at
`data/examples/example/task.json` (`id: "example"`, `role: "example"`, top `example_rr4` with
golden RTL and cocotb TB); it is excluded from train/val/test and can be graded on its own with
`python -m rtlcodingagent.data.grade_difficulty --example`.

**Student-only difficulty rule.** Difficulty labels come only from student rollouts on the served
student endpoint (`STUDENT_BASE_URL`, `STUDENT_MODEL`), persisted to `artifacts/difficulty/task_grades.json`.
Earlier Pass@2 numbers (`passes 22/26`: 10 easy, 2 medium, 1 hard) came from teacher-model rejection
sampling recorded in `artifacts/sft/trajectory_stats.json`; they are teacher rollout statistics,
not student difficulty, and are never read by `build_rl_task_pool.py` or `teacher_sft.py`.
Until `make grade-difficulty` (or local-test `make grade-difficulty-local`) runs against a live
student endpoint, student grades are absent (`Student Pass@k` = `0 / 16` on the dashboard), the
medium RL parquet pool is 0 rows (schema kept valid), and hard teacher SFT has `hard_train_tasks: 0`.
Grades measured with local Pass@2 are a coarse proxy for the Pass@8 bands and are overwritten when
full Pass@8 grading runs.

Rejection sampling still filters both teacher SFT trajectories and the local Pass@2 trajectory
view: a trajectory is kept only when its final RTL passes the task testbench on both Icarus and
Verilator. It is data filtering, not a separate training stage or checkpoint.

Why the default is SFT -> RL, with MOPD after RL (optional):

- Hard RTL tasks give an untrained student near-zero reward signal (all-fail groups have zero
  advantage). Strong cloud teachers on Alibaba Cloud Model Studio (default `qwen4-max`, fallback
  `qwen3.7-plus`, `HARD_TEACHER_MODELS`, `enable_thinking` on, `DASHSCOPE_API_KEY` from the user's
  shell environment or repo-root `.env`) supply verified solutions and reasoning traces into policy support via SFT;
  tasks no teacher solves within its attempt budget are dropped rather than labeled with
  failures (`rtlcodingagent/data/teacher_sft.py`).
- Medium tasks sit in the zone where group-relative advantage has non-zero variance, so RL on
  the group-bound mixed harnesses explores productively. Easy tasks are already solved by the
  student and are discarded so rollout and dual-sim budget is not spent re-solving them.
- MOPD sits after RL because its role here is **model merging**: after separate RL/SFT domain
  experts exist (e.g. RTL generation vs tool-use repair), MOPD supervises student on-policy
  rollouts with token-level KL from those teachers plus the gated outcome reward, mitigating the
  see-saw effect when fusing capabilities. A single-model run has nothing to merge, so MOPD is
  skipped by default.

Public precedent: MiMo-V2-Flash's post-training paradigm is Multi-Teacher On-Policy
Distillation (MOPD, [arXiv 2601.02780](https://arxiv.org/abs/2601.02780) §4.1/§4.4): general
SFT -> domain-specialized teachers (RL/SFT) -> student on-policy rollouts supervised by
token-level KL rewards from teachers **plus** a verifiable outcome reward. MiMo-V2.6 extends
this to MOPD2 with prefix-conditioned rollouts. On-policy distillation with reverse KL is
also the Thinking Machines formulation; GKD (Agarwal et al., 2023) is the co-located
full-logits variant.

## Formulation

The formulation below applies to the optional MOPD (OPD) stage. For prompt x and student rollout y ~ pi_S:

```
r_t     = logp_T(y_t | x, y_<t) - logp_S(y_t | x, y_<t)     # single-sample reverse-KL estimate
R       = w_out * R_gated(y) + w_kl * mean_t(r_t)           # OPD_W_OUT=1.0, OPD_W_KL=0.5
```

`R_gated` is the progressive dense reward (`rtlcodingagent/train/reward.py`, `docs/reward-design.md`):
syntax -> function -> PPA, with syntax and function averaged across their two tools. Stages
`syntax` and `disagree` return the pure outcome reward with **no KL bonus**, so malformed
code and dual-simulator disagreement are never rewarded by the distillation term. `kl_coef` in
`rtlcodingagent/train/configs/opd.yaml` is 0: the teacher KL in the reward replaces the
reference-model KL penalty.

## Group-bound mixed-harness RLVR

Training mixes three white-box harnesses from [XiaomiMiMo/mimoagent](https://github.com/XiaomiMiMo/mimoagent)
branch **`mimo-oss`** (the default `main` branch is an older mini-swe-agent fork without these
classes), following MiMo-V2.6 paper section 6.2: *"a single batch mixes several harnesses, with
each training sample group bound to one harness"*.

- Binding mechanism: `build_rl_task_pool.py` sets each row's `agent_name` by rotating `HARNESS_MIX =
  ("mimocode-agent", "codex-agent", "cc-agent")`. verl expands one row into `n` rollouts for a GRPO
  group, and `harness_registry.run_episode` dispatches on that row's `agent_name` (falling back to a
  deterministic sha256 hash of the group key when `agent_name` is absent). Every rollout in a GRPO
  group therefore runs the same harness; cross-harness advantage is not normalized per harness
  (`algorithm.group_advantage_by_harness: false`) because group members share one harness anyway.
- Install: `pip install 'git+https://github.com/XiaomiMiMo/mimoagent.git@mimo-oss'`.
- Harnesses (`rtlcodingagent/harness/harness_registry.py`):
  - `mimocode-agent` -> `MimocodeAgent` (`agent.type: mimocode-agent`): lowercase tools `bash`, `read`,
    `write`, `edit`, `grep`, `glob`, `task`; chat-completions protocol via `_MimocodeModelShim` which
    preserves `reasoning_content` and `tool_calls`.
  - `cc-agent` -> `CCAgent` (`agent.type: cc-agent`): capitalized tools `Bash`, `Read`, `Write`,
    `Edit`, `Grep`, `Glob`; chat-completions protocol; model-decided compaction loop.
  - `codex-agent` -> `CodexAgent` (`agent.type: codex-agent`): Codex-style tool surface (`exec_command`,
    `apply_patch` when `ptc=False`); mimoagent's Codex client requires the **Responses API**
    (`protocol="responses"`, wired in `_codex_model` via `get_model`), so the serving endpoint must
    expose `/v1/responses` if `codex-agent` runs through the OpenAI Responses client. PTC (programmatic
    tool calling via `code-mode-host` binary) is off by default (`CODEX_AGENT_PTC=0`) so direct tool
    execution needs no extra binary; set `CODEX_AGENT_PTC=1` on a cluster image that ships `code-mode-host`.
- Workspace and hidden verifier: each episode gets a fresh workspace containing `SPEC.md` and
  `instance_json` context; the agent writes RTL (`dut.v` preferred when extracting, or `top.v` /
  newest `.v`/`.sv`). By default `EXPOSE_TESTBENCH=0`: `test_dut.py` is not written into the agent
  workspace, the prompt states the reference testbench is hidden, and agents may write scratch tests
  and run `iverilog` / `verilator`. Grading extracts final RTL and calls the same `compute_reward`
  ladder over the sandbox, returning the same `EpisodeTrace` (`trace.harness = <agent_name>`).
  CodeMidas alignment: hiding the grading testbench prevents test-specific memorization and reward
  hacking; if a task's TB is meant to be visible for TDD, set `EXPOSE_TESTBENCH=1` explicitly.
- Per-harness overrides: `<NAME>_CONFIG` env (`MIMOCODE_AGENT_CONFIG`, `CC_AGENT_CONFIG`,
  `CODEX_AGENT_CONFIG`) picks a YAML config (defaults `example_configs/swe_{mimocode,cc,codex}_agent.yaml`),
  and `RTLCODINGAGENT_HARNESS_CMD_{MIMOCODE,CC,CODEX}_AGENT` forces an external CLI command (mainly for
  debugging; mimoagent's own white-box loop is the default). For cluster AgentLoop serving, wire
  verl `rollout.agent.agent_loop_config_path` or MiMo's `uni_agent` mimoagent runner
  (`MIMOAGENT_HARNESS_SPEC` with `MIXED_HARNESS_MODE=prompt`, where `seed + dataset_index` modulo
  harness count also keeps a prompt's group on one harness). Note that for verl in-process AgentLoop
  to call this repo's `run_episode`, the custom agent loop must be registered in the serving
  verl stack rather than assumed active from `grpo.yaml` alone.
- Why mixed group-bound harnesses and honest scope: training one model across tool schemas and loop
  styles reduces harness-specific overfitting and mirrors MiMo-V2.6's multi-harness motivation. A
  caveat from the paper itself (section 7.2, Table 7): MiMo-V2.6's headline multi-harness RL mixed
  four custom lightweight mini-harnesses built on a shared minimal loop, because full production
  harnesses carry safeguard prompts and rigid workflows that muddy credit assignment.
  `codex-agent` and `cc-agent` here are mimoagent's white-box `DefaultAgent` loops aligned to Codex /
  Claude Code tool surfaces, not wrappers around the Codex CLI or Claude Code CLI binaries; they are
  closer to lightweight white-box loops than to production CLIs, and still add protocol variance
  compared with single-harness RL. Keep ablations able to pin `mix=("mimocode-agent",)` (or one
  `agent_name`) for clean comparisons. External CLIs under `consumers/` remain downstream clients
  of the served endpoint, not training harnesses.

## GRPO with asynchronous partial rollouts at staleness 4

`rtlcodingagent/train/configs/grpo.yaml` targets the XiaomiMiMo/verl fork (`mimo-oss` branch,
v1 trainer with TransferQueue) and enables the MiMo-V2.6 async partial-rollout stack:

- `actor_rollout_ref.rollout.mode: async` with `agent.max_turns: 6` and `calculate_log_probs: true`:
  rollout keeps generation in flight across policy updates instead of draining a full batch
  synchronously, so partial multi-turn episodes resume after weight sync (partial rollouts).
- `trainer.use_v1: true`, `trainer.v1.trainer_mode: colocate_async`,
  `trainer.v1.colocate_async.num_warmup_batches: 1`, and
  `trainer.v1.sampler.max_off_policy_threshold: 4` with `max_off_policy_strategy: drop`: sampler
  bounds how many model versions a prompt group may span. The MiMo paper's main RL uses staleness 4;
  MiMo's open-sourced code `train.yaml` used threshold 2, so 4 is more aggressive and better at
  hiding EDA tail latency. Stale groups beyond the bound are evicted (`drop`) rather than blocking
  training (`wait`). `transfer_queue.enable: true` feeds async samples to the trainer.
- Reusing inference logprobs: `actor.use_rollout_log_probs: true` reuses token logprobs recorded by
  the rollout engine (`mu_old`) instead of recomputing `mu` for resumed partial trajectories, plus
  `loss_agg_mode: prompt-mean` and `use_kl_loss: false` (`kl_ctrl.kl_coef: 0.001` only used if
  reference KL is turned on by a variant).
- Filtering uninformative groups: `algorithm.filter_groups.enable: true` (`metric: reward`,
  `max_inflight_gen_batches: 2`) drops all-pass / all-fail groups whose GRPO advantage is zero
  (MiMo-V2.6 dynamic sampling, section 6.3).
- Reward wiring for MiMo verl: `reward.custom_reward_function.path` / `.name` point to
  `rtlcodingagent/train/reward.py:compute_score` (top-level `reward`, not legacy `reward_model`),
  which reads `ground_truth` (reference TB) and `extra_info.instance_json` (`top`, `ppa`) and
  extracts RTL from `solution_str` or agent output. Launch with Hydra flags:
  `python -m verl.trainer.main_ppo --config-path <abs_dir> --config-name grpo` (`make train-grpo`);
  `--config` is not the flag used by this fork's `main_ppo`.

Should we use staleness 4? Recommendation: **yes as the default target on multi-GPU cluster runs**,
because RTL simulation + 6-turn tool loops have heavy tail latency and async overlap with a staleness
ceiling keeps GPU utilization high while bounding off-policyness. Caveats to monitor and explain:

1. Off-policyness grows with staleness: verl's replay buffer measures staleness in model steps
   (`global_steps - prompt_global_steps + 1 > threshold` evicts). Watch `partial/avg_staleness` and
   staleness histogram (`partial/{0..7}/frac` style buckets) on dashboards.
2. Partial rollout restart bias (MiMo-V2.6 section 5.5): interrupted-and-resumed episodes can bias
   training toward shorter sequences and partially rebuilt KV caches incur re-prefill compute; stale
   KV blocks may also pressure rollout memory. Keep an eye on `ctx_response_length/mean`,
   `train_infer_diff/new_infer/kl` and vLLM KV utilization.
3. Two different async stacks in verl: `trainer.v1.trainer_mode: colocate_async` +
   `trainer.v1.sampler.max_off_policy_threshold` (used here, the MiMo recipe path) is distinct from
   the separate experimental `fully_async_policy` config (`async_training.partial_rollout: True`,
   fractional `async_training.staleness_threshold`, `trigger_parameter_sync_step`). Do not mix keys
   from both stacks in one YAML.
4. Reward pushgateway failures are non-fatal (`reward.py` catches `OSError`), so offline / native
   local sandbox runs still compute rewards without a running Prometheus Pushgateway.

## What else from MiMo / CodeMidas is worth reusing

Prioritized borrowables for RTL RL (reference notes, not all enabled in default code yet):

1. Hidden verifier + clean-container task gating (CodeMidas, arXiv:2609.22068): build tasks from RTL
   code + statement, generate tests against statement and reference RTL, then check in fresh
   containers that starting/broken code fails and reference RTL passes on repeated runs, and
   post-rollout audit leaking/hacked solutions for verifier agreement. We already hide reference TB
   (`EXPOSE_TESTBENCH=0`) and dual-sim verify; next additions are a multi-container fresh-environment
   gate and post-rollout leak probing. CodeMidas also filters to mixed pass/fail tasks (aligned with
   our medium band and `filter_groups`) and uses GRPO with `norm_adv_by_std_in_grpo: false` and
   binary test reward (worth an ablation against our dense progressive reward).
2. Rubric-gated reward (GRS, MiMo-V2.6 section 4.3.1): multiplicative `R = R_test * S_sol * S_beh`
   gating so rubric/process quality never rescues failing RTL tests. Our reward ladder already gates
   PPA and KL behind syntax/sim pass; adding a rubric multiplier for code hygiene (synthesizable
   subset, latch-free, no hardcoded vectors) is a natural extension.
3. Group Advantage Recalibration (GAR, section 4.3.2): an LLM grader inspects a mixed-outcome
   rollout group, flags suspected hacks and zeroes their reward, then rescales advantages in a
   mass-conserving way so hack rewards do not shift group baselines; invalid grader output falls back
   to original advantages. Pair with anti-hack hygiene (section 4.2): fail-to-pass / pass-to-pass
   dual suites, multiple verifier reruns, stripping build artifacts before grading, Hack Agent probes,
   and mimoagent's built-in `antihack` config (available upstream, off by default here; paper keeps
   online hack reward zeroing under a small fraction to avoid suppressing exploration).
4. Group-relative length and segment-level penalties (section 4.3.3): penalize excessively long
   completions relative to passing-group quantiles instead of raw global length, and apply penalties
   at segment granularity (`mask`, `advantage shaping`, `monitor`). Relevant to 6-turn RTL debugging
   loops where verbose repeated compile logs inflate context.
5. Dynamic sampling / Sample Mixer and telemetry (section 6.3, RL dashboard): beyond `filter_groups`,
   MiMo uses adaptive rollout concurrency and sample replay to stabilize batch composition. Mirror
   dashboard metrics such as `dynsam/avg@n`, `dynsam/passrate/zero`, `dynsam/passrate/one`,
   `partial/avg_staleness`, `partial/{0..7}/frac`, `critic/rewards/mean`, `actor/entropy_loss`,
   `actor/pg_clipfrac`, `train_infer_diff/new_infer/kl`, `ctx_response_length/mean` and per-harness
   `train/harness/<id>/training/{rollouts,trained_rollout_share,advantage_mean,positive_adv_rate}`.
   Interpret `trained_rollout_share` as batch composition / gradient share, not benchmark pass rate.
6. MOPD2 (section 5.6): combines full-rollout multi-teacher OPD with prefix-conditioned single-turn
   OPD at assistant-turn boundaries; keep it strictly optional after RL for merging separate domain
   experts, matching our default-off `MOPD_ENABLED` policy.
7. MiMo-V2.6-RL-oss environment contract: 7,684 Apache-2.0 rows across code / cyber / general / webdev /
   music (no RTL subset); we reuse its exact 6-column parquet contract and rule verifier style and
   keep `anti_hack_cleanup: true`, without mixing non-RTL tasks into RTL medium pools.

## MiMo team components

Wherever the MiMo team publishes a component for this stage, RTL Coding Agent uses it:

| Stage | Component | Source |
|---|---|---|
| student base (default) + scale-up options | `Qwen/Qwen3.5-9B` (default); MiMo-V2.6-Flash / Pro (optional scale-up) | `docs/model-selection.md` |
| RL training | verl fork | [github.com/XiaomiMiMo/verl](https://github.com/XiaomiMiMo/verl) |
| rollout harness | `mimocode-agent` / `codex-agent` / `cc-agent` in mimoagent (`mimo-oss` branch) | [github.com/XiaomiMiMo/mimoagent](https://github.com/XiaomiMiMo/mimoagent) |
| RL task / environment contract | MiMo-V2.6-RL-oss | [HF dataset](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss) |
| environment images | `xiaomimimo/mimo-v2.6-rl-oss` | [Docker Hub](https://hub.docker.com/r/xiaomimimo/mimo-v2.6-rl-oss) |

Scope boundary: MiMo-V2.6-RL-oss has no RTL tasks — we borrow its row schema, per-instance
Docker contract and verifier discipline, not its data, and our RTL images carry their own
preprocessing. Keep `anti_hack_cleanup: true` as in the provided configs (dataset update
2026-10-19): the released images ship with anti-hack preprocessing applied, and our funnel +
`docs/safety-playbook.md` hold the equivalent rules on the RTL side.

## Teacher choice

| Teacher | License / terms | Role |
|---|---|---|
| Alibaba Cloud Model Studio `qwen4-max` (primary), `qwen3.7-plus` (fallback) | Model Studio API terms; user supplies `DASHSCOPE_API_KEY` | default Pass@8-hard teacher SFT trajectories with `enable_thinking` (`rtlcodingagent/data/teacher_sft.py`, `HARD_TEACHER_MODELS`); only dual-sim-verified traces kept |
| `Qwen/Qwen3-Coder-480B-A35B-Instruct` | Apache-2.0 | RTL spec/TB generation and domain-teacher option |
| `deepseek-ai/DeepSeek-R1-0528` | MIT | CoT-heavy reasoning teacher ablation |
| `XiaomiMiMo/MiMo-V2.6-Pro` | MIT | optional scale-up teacher / domain expert for post-RL MOPD |
| closed GPT / Claude / Gemini frontier | API terms | excluded from training supervision by default (see `docs/model-selection.md`) |

Bailian teachers are called through the OpenAI-compatible endpoint (`cloud_base_url()`, default `https://dashscope.aliyuncs.com/compatible-mode/v1`, override with `DASHSCOPE_COMPATIBLE_BASE_URL`) with top-level `extra_body={"enable_thinking": True}` for Qwen thinking models. Fill `DASHSCOPE_API_KEY=` in repo-root `.env` (gitignored; never commit it) or export it in the
shell (shell values win). `make` includes `.env`, and `rtlcodingagent/env_utils.py:env_value` also
reads `.env` when running `python -m ...` directly. Set `RTLCODINGAGENT_DOTENV` to override the `.env`
path (used by tests).

Pro and Flash are siblings, not an official parent-child distillation lineage (see
`docs/model-selection.md`); Pro -> Flash self-distillation is our post-training choice and is
MIT-clean on both weights and outputs.

## Serving modes

1. **Remote teacher logprobs (post-RL MOPD serving)**: teacher on its own vLLM endpoint
   (`OPD_TEACHER_BASE_URL`, `:8001`); `prompt_logprobs=0` returns the logprob of each actual
   prompt token, so the teacher scores the student's continuation without generating.
   Caveats pinned at kickoff: chat-template/tokenizer alignment between student rollout and
   teacher scoring prompt; top-k truncation means this is a sampled reverse-KL estimate, not
   the exact full-vocabulary KL.
2. **Co-located full-logits GKD (smoke profile)**: when the teacher fits alongside the
   student (for example a same-tokenizer Qwen3.5 teacher / Qwen3.5-9B student pair), use exact token-level
   KL/JSD on the full vocabulary (TRL `GKDTrainer`-style); verify tokenizer equality first. No truncation, no template mismatch.

Multi-turn extension (MOPD2-style, planned): for TIR trajectories, each assistant-turn
boundary yields a history prefix; the student regenerates one turn from that prefix and the
teacher scores it. This provides dense supervision exactly where outcome rewards are hardest
to design (long tool-use chains).

## Cloud OPD / MOPD plan (optional, off by default)

These tracks are for optional post-RL OPD/MOPD (or local OPSD diagnostics), not the default
`SFT -> RL` path. Two cloud tracks are kept ready; PyTRIO is tried first and Alibaba Cloud Model Studio is the
fallback. Both consume the same verified RTL prompt pool and are judged by the same held-out
eval gate.

Status snapshot:

- Offline data pipeline: complete on the 16-task self-contained RTL corpus (10 single-module,
  6 multi-module). 16/16 records pass Icarus + Verilator verification; split is 13 train /
  2 val / 1 test; all 16 records carry `difficulty: "unrated"` until `grade_difficulty` runs on a
  student endpoint. The recorded local Pass@2 run graded 13 train tasks (passes 22/26: 10 easy,
  2 medium, 1 hard). **That Pass@2 run measured a teacher model, not the student**: it is retained
  only as teacher rollout rejection stats and a recorded local SFT view of 35 rows (13 plain + 22
  teacher trajectories); it is never used as student difficulty. With student-only medium filtering
  (`RL_MEDIUM_ONLY=1`, `task_grades.json` only) and rotating `agent_name` across the three harnesses,
  the current student-ungraded RL pool has 0 rows in Parquet and ms-swift JSONL (schema intact), and
  `teacher_sft.py` reports `hard_train_tasks: 0`. Once a student endpoint is served and graded
  (`make grade-difficulty` with `DIFFICULTY_SAMPLES` (Pass@3 in `.env`) or `make grade-difficulty-local` Pass@2), medium RL rows and hard
  teacher SFT tasks populate from `task_grades.json`.
- Local training: a one-step OPSD smoke was historically measured on the cached
  `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` MLX model (numbers below are from that run).
  `opsd_local.py` now defaults to `mlx-community/Qwen3.5-9B-4bit` (`OPSD_MODEL`), which has not
  been re-measured here; no full SFT, RLVR or MOPD run has executed yet. The CPU smoke path,
  lint, typecheck and unit tests pass.
- Local OPSD: `rtlcodingagent/train/opsd_local.py` uses one initial model as Student and
  fixed privileged Teacher. On Apple M5 (10 CPU cores, 10-core integrated Apple GPU,
  24 GB unified memory; no discrete NVIDIA GPUs), the 1-step smoke sampled 24 completion
  tokens on task `sc-10`, produced mean reverse KL `0.5257`, loss `0.2629`, step wall
  `0.929 s`, total wall `81.76 s` including model load, and peak memory `5.081 GB`.
  The report is `artifacts/opd/local/opsd_report.json`; the LoRA adapter is
  `artifacts/opd/local/adapter.safetensors`.
- PyTRIO: `pytrio-skill`, `pytrio==0.2.13` and `swanlab==0.10.7` are installed in `.venv`;
  workspace authentication is still pending (`trio status` requires `trio login` or
  `PYTRIO_API_KEY`).
- Model Studio: template and validation helper are configured at
  `rtlcodingagent/train/configs/bailian_opd.yaml` and `rtlcodingagent/train/bailian_opd.py`;
  `make bailian-opd-plan` passes validation. `DASHSCOPE_API_KEY` is read from the environment or local `.env` at run
  time; no cloud OPD/MOPD job has been submitted.

Track 1: PyTRIO (first)

1. Authenticate with `trio login` or `PYTRIO_API_KEY`, confirm the workspace with
   `trio status`, and list available teacher/student models; pick a pair with the same
   tokenizer and chat template.
2. For optional post-RL MOPD (off by default), reuse `artifacts/rl/train.parquet` prompts as the MOPD stream. Keep val/test out of
   training. Inputs are prompt-only; the student samples on-policy.
3. Add a PyTRIO adapter to `rtlcodingagent/train/on_policy_distillation.py` (or a sibling
   script) using `trio.ServiceClient()`, a student `TrainingClient`, a student sampler and a
   teacher `SamplingClient`.
4. Per step: sample student completions with old logprobs; compute teacher logprobs on
   `prompt_tokens + completion_tokens`; align only the completion slice; compute
   `reverse_kl = student_logprob - teacher_logprob` and
   `advantage = -kl_penalty_coef * reverse_kl`; train with `loss_fn="importance_sampling"`;
   save sampler weights with `save_weights_for_sampler()`.
5. Log `opd/reverse_kl_mean`, `opd/reverse_kl_std`, completion length/token throughput and
   trainer metrics to SwanLab.
6. Run a small smoke job on the train split before scaling. Acceptance: teacher/student
   tokenizer alignment checks pass; reverse KL is finite and logged; sampler weights are
   saved; `make eval` records a val/test baseline with no regression; val/test never enter
   training.
7. Fallback trigger: if authentication, compatible model availability, quota or OPD API
   behavior blocks the smoke job, switch to Track 2 without changing the dataset or eval
   gate.

Local OPSD details:

- Local hardware check: this workspace is Apple M5 with 10 CPU cores, a 10-core integrated
  Apple GPU and 24 GB unified memory (`sysctl hw.memsize` = 25769803776 bytes). It is not
  10 discrete GPUs and has no NVIDIA VRAM. A 9B 4bit model fits in 24 GB unified memory, which is why
  the local smoke uses OPSD with one model instead of serving separate student and teacher
  models.
- Objective: sample a Student completion from the problem prompt only, score those exact
  completion tokens with the Teacher using the SFT reference RTL as privileged context,
  compute `reverse_kl = student_logprob - teacher_logprob`, set
  `advantage = -kl_coef * reverse_kl`, and update LoRA with a completion-only
  importance-sampling loss. This is sampled-token reverse KL, not full-vocabulary JSD.
- Run: `make train-opsd-local` reads `artifacts/rl/train.parquet` and
  `artifacts/sft/train.jsonl`, pairs the RL medium-task prompts with matching plain SFT rows
  by exact user content (2 pairs with the current medium-only RL pool), and limits the smoke
  to 1 task, 1 step, 24 completion tokens and 4 LoRA layers (rank 8). The checked-in local
  `opsd_report.json` records the earlier measured run on `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`. The
  dashboard TRAINING tab reads the report; the DATA tab reads this run's local pipeline
  artifacts rather than reference-scale planning numbers.
- Scope limit: the local smoke validates sampling, Teacher alignment, reverse-KL advantage,
  gradient update and adapter saving. It does not yet include verifier rewards, held-out
  evaluation, multi-step training or a second teacher checkpoint.

Track 2: Alibaba Cloud Model Studio OPD (second)

1. Configure DashScope credentials and Model Studio access; confirm a teacher/student pair
   in the same model family with aligned tokenizers. The teacher must be a Model Studio
   model ID, not a HuggingFace weight path, and should be stronger than the student.
2. Resolve and validate the repo template with `make bailian-opd-plan`; submit through the
   Python SDK `AgenticRL().run(...)`, a YAML config, or
   `make bailian-opd-submit` / `dashscope rl jobs create --config config.yaml`. Setting
   `teacher_model` enables OPD; `training.type` selects full-parameter `pg_opd` or
   `pg_opd_lora`. The template keeps `functions: null` for pure Model OPD, places LoRA
   fields under `training.hyper_parameters` only for `pg_opd_lora`, and prunes them for
   `pg_opd`. `make bailian-opd-submit` requires `DASHSCOPE_API_KEY` and the `dashscope`
   CLI; the key stays in the local shell/.env and is never written to the resolved YAML.
3. Start with pure Model OPD (`functions=None`) on the same prompt pool. If tool-use
   supervision is needed, evaluate Agentic OPD with custom Rollout and/or Reward components
   on Function Compute.
4. Record the constraints: `kl_loss_coef` is not consumed in OPD mode; continuing from a
   saved checkpoint currently requires account-manager enablement.
5. Acceptance mirrors Track 1: the smoke job finishes, distillation metrics are visible,
   the held-out eval gate runs, and cost/metrics are compared with PyTRIO before scale-up.

Selection rule: keep both tracks on the same RL pool, teacher/student family constraints
and eval gate; choose the track that first completes a clean smoke run and shows a
measurable held-out improvement within the same compute budget.

## Data, compute, telemetry

- No new corpus for post-RL MOPD: MOPD reuses RL-pool prompts (`artifacts/rl/*.parquet`, medium
  tasks) or domain-expert prompt pools after RL. The student generates on-policy; the teacher only scores.
- Teacher serving: Pro (42B active) ~16x H100 or MXFP4 on 8x H100; Qwen3-Coder-480B (A35B)
  ~8x H100. A MOPD run is ~1-2k H100-hours, cheaper per supervised token than RLVR because
  the KL path needs no simulator; the outcome term still pays gated verification.
- `make opd-audit` (`python -m rtlcodingagent.train.on_policy_distillation`) samples student rollouts, measures the mean
  reverse KL to the teacher and writes   `artifacts/opd/audit.parquet`. Run it after RL before MOPD: large gap -> merging teachers via
  MOPD may add capability; small gap -> keep the RL checkpoint and skip MOPD (default).
- Every scored rollout emits an `opd` span (teacher, mean_reverse_kl, gate, reward) into the
  trace store; KL curves and gate rates are rtlcodingagent/dashboard/Alertmanager inputs like any other
  reward span (`docs/ops-runbook.md`).

## Ablation matrix

Default `SFT -> RL` vs SFT-only baseline and optional `SFT -> RL + MOPD`
(`MOPD_ENABLED=true make train-mopd`), all on the same data, group-bound harness mix and eval
gate (with a pinned-harness `mimocode-agent`-only arm to isolate harness mixing). On SFT, compare
student-graded Pass@8-hard cloud teacher trajectories (default `SFT_DATA_MODE=teacher-hard`)
against the local Pass@2 view (`SFT_DATA_MODE=local-pass2`, plain + rejection-sampled trajectories)
or with teacher trajectories removed. Harness assignment stays group-bound per run; only
student-graded prompts from the medium bucket enter RL.
Reward-shape ablation on the RL row: progressive dense ladder (default) vs sparse binary gate
vs PPA-off, same data and budget (`docs/reward-design.md`).
Promotion rule unchanged: any objective or teacher swap must rerun `make eval` and beat the
recorded baseline (`rtlcodingagent/eval/pass_at_k_reporter.py`).