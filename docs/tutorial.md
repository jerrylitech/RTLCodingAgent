# Tutorial

This guide walks the whole lifecycle in order. Every step lists the command, what it produces,
and what to check before moving on. Two hardware profiles are supported throughout:

| Profile | Hardware | Use |
|---|---|---|
| smoke | 1 node, 1-8 GPUs (24 GB+), Docker | develop, debug, small corpora, single-node scripts |
| production | Flash: 2 nodes x 8 H100-80G; Pro: 8 nodes x 8 H100-80G; Ray cluster + sandbox pool | real training runs |

Nothing here requires a commercial EDA license.

## 0. Prerequisites

- Python 3.12+, Docker (with compose v2), git.
- Production only: Kubernetes + KubeRay, or a set of VMs with passwordless SSH and a shared
  filesystem (NFS/Lustre) for `artifacts/`.
- Liberty files for PPA: place `nangate45/typical.lib` (and optionally sky130) under
  `rtlcodingagent/sandbox/pdk/` — see `rtlcodingagent/sandbox/pdk/README.md`. Without them `/ppa` cannot run; the reward
  ladder still works with `REWARD_USE_PPA=0`.

```bash
git clone https://github.com/jerrylitech/RTLCodingAgent.git && cd RTLCodingAgent
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Check: `python -c "import ray, verl"` succeeds only after installing verl separately
(`pip install verl`); the repo pins it at kickoff. `make test` runs the pure unit tests
(reward ladder, OPD math, schema) without GPUs or network.

## 1. Sandbox: build and scale

```bash
make sandbox-build                 # rtlcodingagent/sim:0.1
SANDBOX_REPLICAS=4 make sandbox-up # replica pool, host ports 8080-8083
curl -s localhost:8080/healthz     # {"ok":true}
```

Single-node smoke instead: `docker run -p 8080:8080 -p 9100:9100 rtlcodingagent/sim:0.1`.

No Docker (native macOS / Linux EDA tools): `make sandbox-local` serves the same FastAPI sandbox on
`127.0.0.1:8080` (override `LOCAL_SANDBOX_PORT`) with `PATH` prepended by `.venv/bin` (cocotb) and
`LOCAL_EDA_BIN` (default `$(HOME)/homebrew/bin`, override to `/opt/homebrew/bin` on Apple Silicon
Homebrew if tools live there; this machine keeps them in `~/homebrew/bin`). It uses host `iverilog`,
`verilator`, `yosys`, `sta` directly; `SANDBOX_PROM_PORT` (default `9100`) moves the metrics port if
busy and reward does not fail if Prometheus Pushgateway is offline. `curl -s localhost:8080/healthz`
returns `{"ok":true}`.

Check: `curl -s localhost:8080/compile -H 'content-type: application/json' -d
'{"sources":{"dut.v":"module dut(input clk, output reg q); always @(posedge clk) q <= 1; endmodule"}}'`
returns `"ok": true` with `parse_ok/elab_ok` fields. Export the pool for every later stage:

```bash
export SANDBOX_URLS=http://localhost:8080,http://localhost:8081,http://localhost:8082,http://localhost:8083
```

## 2. Telemetry first

```bash
make telemetry-up   # collector:4318, Prometheus:9090, pushgateway:9091, Grafana:3000
```

Open Grafana (admin/admin), dashboard "rtlcodingagent". Prometheus targets should show vLLM (once
serving), sandbox replicas (9100/9110-9113), harness exporter, pushgateway. Alerts live in
`rtlcodingagent/telemetry/alerts.yml`: sim p95, timeout rate, dual-sim disagreement, rollout throughput.

Check: `curl -s localhost:9090/api/v1/targets | jq '.data.activeTargets[].health'`.

## 3. Data funnel

Smoke (single node, small slice):

```bash
make data   # ingest -> normalize -> dedup -> annotate -> align -> verify -> split -> SFT views
```

Cloud teachers use Alibaba Cloud Model Studio (DashScope) and are configured in repo-root
`.env` (copy from `.env.example`; `make` targets and direct `python -m` runs load it via
`env_utils`): `DASHSCOPE_COMPATIBLE_BASE_URL` (OpenAI-compatible base URL including `/v1`),
`DASHSCOPE_API_KEY`, and `HARD_TEACHER_MODELS` (`qwen4-max,qwen3.7-plus`). Annotation and SFT-view
teachers use the first `HARD_TEACHER_MODELS` entry unless `TEACHER_MODEL` overrides it. Optional
`TEACHER_EXTRA_BODY` (JSON) passes extra request fields, for example
`TEACHER_EXTRA_BODY='{"enable_thinking":false}'` for non-thinking annotation calls. For direct
shell runs you can also export these variables (shell exports win over `.env`). `make data-ray`
submits a remote job; pass `DASHSCOPE_COMPATIBLE_BASE_URL` and `DASHSCOPE_API_KEY` through the
Ray job runtime environment.

Production (Ray cluster):

```bash
make cluster-up                                  # or deploy/ray/node.sh on each VM
export RAY_ADDRESS=http://<head>:8265
export DASHSCOPE_COMPATIBLE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
make data-ray                                    # ray job submit -m rtlcodingagent.data.ray_data_funnel
ray job list --address "$RAY_ADDRESS"            # watch status
```

Tunables: `RAY_CONCURRENCY_NORMALIZE/DEDUP/ANNOTATE/VERIFY`, `RAY_DATA_IN`. The funnel writes
the same `artifacts/verified.jsonl` contract in both paths, then `split` writes the shared
`artifacts/splits/manifest.json` and `artifacts/sft/{train,val,test}.jsonl`; `make data`
additionally runs Pass@8 difficulty grading (`grade_difficulty`: 8 samples per task at
`temperature=0.8`, `top_p=0.8`; medium = pass rate 0.25-0.75 -> RL, hard = <0.25 -> cloud teacher
SFT, easy = >0.75 -> discarded), generates hard-task teacher trajectories with Alibaba Cloud
Model Studio teachers (`teacher_sft`, `DASHSCOPE_API_KEY` from `.env`), assembles the SFT training
set (`SFT_DATA_MODE=teacher-hard` by default), and builds medium-only rows with rotating group-bound
`agent_name` (`mimocode-agent`, `codex-agent`, `cc-agent`) into `artifacts/rl/*.parquet` from the train
split. Grading requires a live student endpoint (step 4); without `task_grades.json`, student grades
are absent and the medium RL pool is 0 rows. Local Pass@2 test mode is `make grade-difficulty-local`
(`DIFFICULTY_LOCAL_TEST=1`: 2 easy, 1 medium, 0 hard). Repo `.env` sets `DIFFICULTY_SAMPLES=3`
(Pass@3 on local test: 0/3 hard, 1-2/3 medium, 3/3 easy) while the code default without that
override is Pass@8. Split and reuse rules: `docs/data-splits.md`.

Check: `make dashboard` → Data funnel tab shows kept/dropped per stage; disagreement count is
0 or explained. Units doctrine: `docs/scale-and-units.md`.

## 4. Serve the student endpoint

```bash
# smoke: single GPU
bash rtlcodingagent/serve/launch_vllm.sh
# Qwen3.5-9B on 2 GPUs (dense model: tensor parallel only, no expert parallel)
TENSOR_PARALLEL_SIZE=2 bash rtlcodingagent/serve/launch_vllm.sh
# optional MoE scale-up line (MiMo-V2.6-Pro): enable expert parallel
MODEL=XiaomiMiMo/MiMo-V2.6-Pro TENSOR_PARALLEL_SIZE=8 ENABLE_EXPERT_PARALLEL=1 bash rtlcodingagent/serve/launch_vllm.sh
```

`launch_vllm.sh` defaults to `MODEL=Qwen/Qwen3.5-9B`, `--reasoning-parser qwen3` and
`--language-model-only` (`LANGUAGE_MODEL_ONLY=0` to disable the latter). For thinking rollouts the
client sends `chat_template_kwargs: {"enable_thinking": true}` (or DashScope top-level
`enable_thinking: true`). Install the rollout harness from the `mimo-oss` branch before RL:

```bash
pip install 'git+https://github.com/XiaomiMiMo/mimoagent.git@mimo-oss'
```

Check:

```bash
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model":"Qwen/Qwen3.5-9B",
  "messages":[{"role":"user","content":"Write a Verilog 2-to-1 mux."}]}'
```

Pass@8 grading uses the same endpoint via `STUDENT_BASE_URL` (`STUDENT_API_KEY` default `local`,
`STUDENT_MODEL` default `Qwen/Qwen3.5-9B`; `make grade-difficulty`, local test `make grade-difficulty-local`).
Grades write `artifacts/difficulty/task_grades.json`; rebuild RL pool after grading with
`python -m rtlcodingagent.data.build_rl_task_pool` (or `make data`). Historical teacher Pass@2 stats
in `trajectory_stats.json` do not count as student difficulty. The standalone example task in `data/examples/example/task.json`
(`role: "example"`) is graded separately with
`python -m rtlcodingagent.data.grade_difficulty --example` and is excluded from train/val/test.

The same endpoint serves rollout, eval and external consumers (`consumers/`: Pi, Codex,
Claude Code, MiMo Code and DeepSeek Harness demos).

## 5. SFT (hard-task cloud teacher trajectories)

Fill `DASHSCOPE_API_KEY=` in repo-root `.env` (gitignored, never commit) or `export` it in the shell
(shell wins). Both `make` and direct `python -m` (`env_utils.env_value`) read `.env`; endpoint defaults
to `DASHSCOPE_COMPATIBLE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`. `teacher_sft.py` calls Alibaba Cloud
Model Studio's OpenAI-compatible endpoint with `enable_thinking` for `HARD_TEACHER_MODELS`
(default `qwen4-max`, fallback `qwen3.7-plus`), and keeps only trajectories whose final RTL passes
Icarus and Verilator. Tasks unsolved by all teachers are dropped into `dropped_ids`.

```bash
make teacher-sft-plan   # offline dry run: lists teachers, endpoint, hard train task count
make data               # funnel + Pass@8 grading + teacher_sft + medium-only RL pool
# or run teacher SFT alone after grading:
# make teacher-sft

make train-sft          # 4-bit QLoRA on Qwen/Qwen3.5-9B (ms-swift) -> artifacts/ckpt/sft-qlora
make sft-merge          # merge LoRA into bf16 -> artifacts/ckpt/sft (input to RL)
make ray-sft            # optional: submit swift_sft.sh as a Ray job
```

Default SFT input is `artifacts/sft/teacher_hard/train.jsonl` via `SFT_DATA_MODE=teacher-hard`
(assistant turns carry `reasoning_content` plus final RTL in `content`). If teacher trajectories have
not been generated yet, `build_sft_train_set.py` falls back to the local Pass@2 views with a warning;
`SFT_DATA_MODE=local-pass2` explicitly selects `train.jsonl` + `trajectories/train.jsonl`. Local test
mode uses Pass@2 (`DIFFICULTY_LOCAL_TEST=1`, 2 easy / 1 medium / 0 hard); main runs use Pass@8
(`temperature=0.8`, `top_p=0.8`, medium 2-6 passes). Pro-line full SFT option:
`SFT_MODE=full MODEL=XiaomiMiMo/MiMo-V2.6-Pro bash rtlcodingagent/train/swift_sft.sh` (ms-swift + ZeRO-3).

Check: loss curve in the logger; `artifacts/ckpt/sft/config.json` exists after `make sft-merge`; run a
50-prompt eval slice before RL (step 8).

## 6. RL on medium tasks: GRPO / DAPO (group-bound mixed harnesses)

Serve `artifacts/ckpt/sft` with `make serve` (or your vLLM launcher), make sure student medium grades
exist (`make grade-difficulty` or `make grade-difficulty-local` plus `build_rl_task_pool`), then run
GRPO or DAPO on medium tasks (`RL_MEDIUM_ONLY=1` default). Each RL row carries one `agent_name`
rotating over `mimocode-agent`, `codex-agent`, `cc-agent`; verl's `n` repeats per row share that
harness (group-bound mixing). `harness_registry.py:run_episode` executes mimoagent's white-box
`MimocodeAgent` / `CodexAgent` / `CCAgent` loops (`mimo-oss` branch). For `codex-agent`, the serving
endpoint must support `/v1/responses` (Responses API); `CODEX_AGENT_PTC=0` default avoids `code-mode-host`.

`grpo.yaml` uses MiMo verl v1 async partial rollouts with staleness 4:
`rollout.mode: async`, `trainer.v1.trainer_mode: colocate_async`,
`trainer.v1.sampler.max_off_policy_threshold: 4` + `max_off_policy_strategy: drop`,
`use_rollout_log_probs: true`, `loss_agg_mode: prompt-mean`, `filter_groups.enable: true`,
`reward.custom_reward_function` -> `reward.py:compute_score`.

```bash
make train-grpo      # staleness-4 async GRPO on medium tasks (group-bound mixed harnesses)
make train-dapo      # async, clip-high, filter_groups, overlong buffer
make train-grpo-pro  # Megatron scale-up config
# or run the default pipeline end to end: make train-pipeline  (SFT -> sft-merge -> GRPO)
# or submit to the cluster: make ray-grpo / ray-dapo
```

Do not mix `trainer.v1.sampler.max_off_policy_threshold` with the separate experimental
`fully_async_policy` (`async_training.partial_rollout` / fractional `staleness_threshold`) keys.

Reward: progressive syntax -> function -> PPA ladder (`docs/reward-design.md`). Knobs:
`REWARD_USE_PPA`, `REWARD_W_SYN/_FUN/_PPA`. Verification cost is bounded by layer gating and
(code hash, constraints) caching; size the sandbox pool so dual-sim finishes inside the rollout
window (`docs/distributed.md` sizing math).

Check: reward mean rises while `disagree` rate stays < 1%; group advantage variance is non-zero;
staleness stays bounded (`partial/avg_staleness`, evictions at `max_off_policy_threshold: 4`) and
`ctx_response_length/mean` shows no downward length-collapse trend from partial-rollout resumes.

## 7. Optional post-RL MOPD (off by default)

OPD is not part of the default pipeline. When you have trained domain experts (for example separate
RL specialists) and want to merge them into the RL student checkpoint, enable MOPD explicitly after
RL:

```bash
# teacher endpoint on :8001 (only if not using an API teacher); point OPD_TEACHER_MODEL at it
TENSOR_PARALLEL_SIZE=8 ENABLE_EXPERT_PARALLEL=1 bash rtlcodingagent/serve/launch_teacher.sh
export OPD_TEACHER_BASE_URL=http://localhost:8001/v1
make opd-audit                          # post-RL KL gap check -> artifacts/opd/audit.parquet
MOPD_ENABLED=true make train-mopd       # runs opd.yaml (student model.path = artifacts/ckpt/rl) -> artifacts/ckpt/mopd
# equivalent alias: MOPD_ENABLED=true make train-opd
# plain `make train-mopd` or `make train-opd` without MOPD_ENABLED prints a skip message and exits 0
```

`make opd-audit` prints `mean_reverse_kl`; near-zero means teachers add little on-policy signal, so
skipping MOPD (the default) is best. MOPD combines dense reverse-KL reward with the gated outcome
reward (`docs/training-objectives.md`); every scored rollout emits an `opd` span (teacher, mean KL,
stage, reward) into the trace store. Optional cloud Model Studio OPD templates
(`bailian_opd.yaml`, `make bailian-opd-plan` / `make bailian-opd-submit`) likewise apply only to an
explicitly requested post-RL run.

Check (when enabled): Grafana KL panel trends down; stage distribution shifts from `syntax` /
`disagree` toward `sim_pass` / `ppa`.

## 8. Evaluation and the release gate

```bash
make eval   # VerilogEval / RTLLM / CVDP open split, pass@k reporter
```

The reporter exits non-zero on regression vs `artifacts/eval/baseline.json`. Promotion rule:
any base/teacher/objective swap must rerun `make eval` and beat the recorded baseline.

Check: `artifacts/eval/report.md` failure attribution per stage; update the baseline only
after a deliberate promotion.

## 9. Operate: bad-case loop

```bash
make dashboard   # funnel / eval leaderboard / bad cases
```

Bad cases = traces with `gate NOT IN ('sim_pass','ppa')`, clustered by stage and source. Each
cluster becomes an issue (repro, trace id, stage, hypothesis); accepted issues add a data rule
and a regression test, then the funnel and eval gate rerun. This is the closed loop from
production behavior back to data and training config (`docs/ops-runbook.md`).

## 10. Production checklist

- [ ] Liberty files present; `/ppa` smoke-tested on one known-good design.
- [ ] `artifacts/` on shared storage; checkpoint dirs writable by all ranks.
- [ ] Teacher API keys / endpoint secrets injected via env, never committed.
- [ ] Alerts routed (Alertmanager); SLOs reviewed (`docs/ops-runbook.md`).
- [ ] Rollback: previous checkpoint + previous baseline.json kept; release gate blocks regressions.
- [ ] Ray head GCS fault tolerance enabled (KubeRay) or head restart runbook documented.

## Troubleshooting

| Symptom | First check | Fix |
|---|---|---|
| `/compile` always fails | sources include the python TB? | server filters HDL by extension; ensure your adapter does the same |
| sim p95 alert | pool size vs corpus tail | scale replicas; per-task timeout already bounds stragglers |
| disagreement alert | TB semantic drift or hacking | quarantine TB, re-verify dual-sim, inspect traces |
| reward stuck at 0.0 or 0.1 | one or both syntax tools fail | fix syntax; both tools must pass to open L1 |
| all-zero advantages | whole group fails at one stage | ladder gives partial credit; if still zero, task too hard — DAPO filter_groups |
| vLLM OOM at startup | `MAX_MODEL_LEN` x concurrency | lower len/utilization, raise TP |
| NCCL hang | fabric / straggler | `NCCL_ASYNC_ERROR_HANDLING=1`, resume from checkpoint |
| Ray object store spill | batch pressure | raise object_store_memory, lower concurrency |
| MOPD KL ~ 0 (only if MOPD enabled) | teacher already matches the RL student | skip MOPD (already off by default), keep the RL checkpoint |
| `/ppa` area = 0 | liberty missing or synth failed | read `/ppa` log; place liberty under `rtlcodingagent/sandbox/pdk/` |