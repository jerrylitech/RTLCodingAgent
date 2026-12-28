# 💻 RTL Coding Agent

[![CI](https://github.com/jerrylitech/RTLCodingAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/jerrylitech/RTLCodingAgent/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

English | [中文](README.zh.md)

**A subproject of [Coding Agent](https://github.com/jerrylitech/CodingAgent): an open-source lifecycle for RTL (Verilog / SystemVerilog) coding agents.**

RTL Coding Agent turns open RTL corpora into verified code models. Every lifecycle stage has
scripts, configs, bilingual design docs, and acceptance criteria in this repository, with
telemetry-first operations.

data -> model -> training -> inference -> harness -> evaluation -> safety -> operations

Default curriculum and stack:
- Pass@8 difficulty grading on the student (`Qwen/Qwen3.5-9B`, 8 samples per task at `temperature=0.8`, `top_p=0.8`): medium (`0.25-0.75` pass rate, 2-6 passes of 8) goes to RL, hard (`<0.25`, 0-1 passes) goes to cloud teacher SFT (`qwen4-max`, fallback `qwen3.7-plus`, `DASHSCOPE_API_KEY` filled in repo-root `.env`), easy (`>0.75`) is discarded, and tasks unsolved by all teachers are dropped. Local tests stay Pass@2 (`make grade-difficulty-local`: 2 easy, 1 medium, 0 hard). Difficulty comes ONLY from student rollouts (`artifacts/difficulty/task_grades.json`); historical Pass@2 numbers (`22/26` in `trajectory_stats.json`) are teacher-model rollout stats and never count as student difficulty. Until a student endpoint is served and graded, `Student Pass@k` is `0 / 16` and the medium RL pool / hard teacher SFT pools are 0 rows.
- Standalone example task `data/examples/example/task.json` (`id: "example"`, top `example_rr4`, golden RTL + cocotb TB) is excluded from train/val/test and graded on its own with `python -m rtlcodingagent.data.grade_difficulty --example`.
- Training default is single-model `SFT -> RL` (`make train-pipeline` = `train-sft` -> `sft-merge` -> `train-grpo`) with group-bound mixed white-box harnesses (`mimocode-agent` | `codex-agent` | `cc-agent`): a batch mixes harnesses, each GRPO group bound to one harness. GRPO uses MiMo verl async partial rollouts with staleness bound 4 (`trainer.v1` `colocate_async`). OPD runs only after RL as optional MOPD model merging (`MOPD_ENABLED=true make train-mopd`), off by default.

| Stage | Module | Stack |
|---|---|---|
| Data | `rtlcodingagent/data/` | HF datasets, git, DuckDB + Parquet, MinHash, slang/verible, dual-sim verification; Ray Data distributed funnel |
| Model | `docs/model-selection.md` | default student `Qwen/Qwen3.5-9B` (native thinking) with 4-bit QLoRA SFT; optional MiMo-V2.6-Flash / Pro scale-up lines (MIT) |
| Training | `rtlcodingagent/train/` | hard-task cloud teacher SFT (Alibaba Cloud Model Studio Qwen4 etc.), GRPO / DAPO RL on medium tasks, optional post-RL MOPD model merge (off by default), progressive dense rewards (syntax -> function -> PPA) |
| Inference | `rtlcodingagent/serve/` | vLLM OpenAI-compatible server (TP / PP / DP + expert parallel, mp or ray executor), shared by rollout / eval / consumers |
| Harness | `rtlcodingagent/harness/`, `rtlcodingagent/sandbox/` | group-bound mixed harnesses `mimocode-agent` \| `codex-agent` \| `cc-agent` from mimoagent (`mimo-oss` branch) over one EpisodeTrace; Docker EDA sandbox or native `make sandbox-local` (Icarus + Verilator + cocotb + Yosys + OpenSTA) |
| Evaluation | `rtlcodingagent/eval/` | VerilogEval, RTLLM, CVDP (open split), pass@k reporter with failure attribution |
| Safety | `docs/safety-playbook.md` | pre-release red/blue gates: reward hacking, verifier loopholes, hardware Trojans, contamination checks; layered gates, every attack becomes a regression test |
| Operations | `rtlcodingagent/telemetry/`, `rtlcodingagent/dashboard/` | OpenTelemetry, Prometheus, Grafana, trace store, eight-stage smoke dashboard with annotation / feedback / test tabs, local feedback collector, data / eval kanban, release gates |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make sandbox-build     # build the EDA sandbox image
SANDBOX_REPLICAS=4 make sandbox-up   # verification replica pool
make telemetry-up      # collector + prometheus + pushgateway + grafana
make serve             # vLLM endpoint on :8000 (TENSOR_PARALLEL_SIZE / ENABLE_EXPERT_PARALLEL)
make data              # funnel -> split -> Pass@8 grading -> hard teacher SFT -> medium-only RL pool
make cluster-up        # KubeRay cluster (or deploy/ray/node.sh on each VM)
make data-ray          # distributed funnel on Ray Data
make teacher-sft-plan  # offline plan check for cloud hard-task teachers (set DASHSCOPE_API_KEY in .env to run)
make train-sft         # ms-swift 4-bit QLoRA SFT on Qwen/Qwen3.5-9B -> artifacts/ckpt/sft-qlora
make sft-merge         # merge LoRA into bf16 -> artifacts/ckpt/sft (RL input model)
make sandbox-local     # native sandbox on 127.0.0.1:8080 (uses ~/homebrew/bin EDA tools + .venv cocotb, no Docker)
make grade-difficulty  # student Pass@8 grading against STUDENT_BASE_URL (local Pass@2: make grade-difficulty-local)
make train-grpo        # verl GRPO, group-bound mixed harnesses, staleness-4 async; train-grpo-pro: Megatron 8 nodes
make train-pipeline    # default pipeline: train-sft -> sft-merge -> train-grpo
make train-mopd        # optional post-RL MOPD: skips unless MOPD_ENABLED=true
make eval              # pass@k suites + reporter + regression gate
make dashboard         # Streamlit kanban: data funnel, eval leaderboard, bad cases
make smoke             # CPU smoke episode + eight-stage dashboard with annotation / feedback tabs (golden tier)
make smoke-open100     # offline data-stage smoke on 100 real open-source RTL samples
make internal-benchmark   # regenerate the frozen internal benchmark manifest
SMOKE_WITH_MODEL=1 make smoke   # opt-in model tier
make test lint typecheck   # CPU-only checks: lint, types, unit tests
```

`make test lint typecheck` and `make smoke` run on CPU. The smoke runner writes
`artifacts/smoke/dashboard.html` (eight-stage bilingual dashboard with ANNOTATION,
FEEDBACK, PEOPLE, DOCS and TEST tabs, an account menu with demo sign-in, account switching
and role-based tab access, this run's local telemetry, and bilingual documentation sub-documents); the FEEDBACK tab posts to the local
feedback collector
(`python -m rtlcodingagent.harness.user_feedback_collector serve`,
`http://127.0.0.1:8787/feedback`). Verified consenting submissions export as augmentation
candidates. Training and serving configs are plan artifacts; CI runs CPU tests only.

Step-by-step walkthrough with checks and troubleshooting: `docs/tutorial.md` and the
project homepage. Cluster topology and sizing: `docs/distributed.md`.

None of the commands above require commercial EDA licenses. Commercial tools (VCS / Design
Compiler / PrimeTime / UVM simulators) are supported through the adapter contract in
`docs/eda-semantic-delta.md`.

## Design docs

- `docs/engineering-challenges.md` - per-stage engineering difficulties and
  pain points, key design judgments, human/AI split, acceptance criteria
- `docs/architecture.md` - components, rollout/verification/training decoupling, sync vs async
- `docs/distributed.md` - Ray cluster topology, parallelism axes, sizing math, failure modes
- `docs/tutorial.md` - full walkthrough: clone -> sandbox -> data -> SFT/RL (optional MOPD) -> eval -> ops
- `docs/model-selection.md` - two-line bases, teacher tiers, distillation legality, Pro/Flash relationship
- `docs/training-objectives.md` - SFT / RLVR default ladder, optional post-RL MOPD, KL formulation,
  group-bound mixed-harness RLVR, staleness-4 async GRPO, MiMo/CodeMidas borrowables, ablations
- `docs/reward-design.md` - progressive dense reward ladder, anti-hacking, calibration
- `docs/data-spec.md` - sample schema, port metadata, PPA constraints, splits, SFT distilled views
- `docs/data-splits.md` - task split manifest, difficulty and module fields, dataset reuse rules
- `docs/scale-and-units.md` - units doctrine and per-stage volume targets
- `docs/dataset-budget.md` - subset statistics estimates (rows, tokens, storage, per-sample sizes) and mixing ratios
- `docs/eda-semantic-delta.md` - open vs commercial EDA semantics, adapter contract
- `docs/ops-runbook.md` - telemetry, SLOs, retention, bad-case mining and response ladder, feedback collection, pre-launch checklist, release gates
- `docs/safety-playbook.md` - pre-release red/blue gates, reward-hacking probes, release gates
- `docs/ic-task-taxonomy.md` - flow-to-task method and the DE/DV/DFT/SYN/STA/PD/K-lib/IP catalog
- `docs/context-ontology.md` - ontology, context packs, skill registry, tool contracts
- `docs/eval-signoff.md` - coverage instrumentation and the open-flow signoff proxy gate
- `docs/trajectory-schema.md` - six-segment trajectories incl. engineer corrections
- `docs/smoke-test.md` - local smoke episode: seeded counter task, golden vs 9B rollout tiers, acceptance criteria

Every doc has a Chinese counterpart (`*.zh.md`).

## References

- Xiaomi LLM-Core Team. "MiMo-V2.6: Scaling Reinforcement Learning Towards
  Self-Improvement." arXiv:2610.11959 (2026). Cited for groupwise agentic grading,
  multi-layer reward-hacking defense and async RL topology
  (`docs/reward-design.md`, `docs/distributed.md`).
- Xiaomi LLM-Core Team. "MiMo-V2-Flash Technical Report." arXiv:2601.02780 (2026).
  Cited for MOPD (multi-teacher on-policy distillation) objectives
  (`docs/training-objectives.md`).
- [XiaomiMiMo/mimoagent](https://github.com/XiaomiMiMo/mimoagent) (`mimo-oss` branch). Cited for the white-box
  `MimocodeAgent`, `CodexAgent` and `CCAgent` rollout loops used as the three group-bound RL harnesses
  (`rtlcodingagent/harness/harness_registry.py`).
- CodeMidas ([arXiv:2609.22068](https://arxiv.org/abs/2609.22068)). Referenced for hidden-verifier task
  construction, clean-container reference-fail/pass gating and mixed pass/fail task filtering (`docs/training-objectives.md`).
- [XiaomiMiMo/MiMo-V2.6-RL-oss](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss)
  (Apache-2.0). Cited for the RL row contract (`agent_name`, `reward_model`, `instance_json`),
  per-instance Docker environments and rule-style verifiers (`docs/data-spec.md`);
  the dataset itself has no RTL tasks.

The red/blue safety playbook (`docs/safety-playbook.md`) passes before release; canary and
rollback gates then run in Ops.

## Consumers

Third-party coding agents consume the served endpoint as ordinary clients:

- `consumers/pi-demo/` — [Pi](https://github.com/earendil-works/pi) (MIT): OpenAI-compatible provider config
- `consumers/codex-demo/` — [Codex](https://github.com/openai/codex) (Apache-2.0): custom `model_providers` config
- `consumers/claude-code-demo/` — [Claude Code](https://github.com/anthropics/claude-code): Anthropic Messages route on the same endpoint
- `consumers/mimo-code-demo/` — [MiMo Code](https://github.com/XiaomiMiMo/MiMo-Code): Custom Provider config
- `consumers/deepseek-harness-demo/` — [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (MIT): custom OpenAI-compatible provider in `cordis.patch.yml`

All five (including Pi) are downstream consumers of the served model endpoint only, not training
harnesses; RL training uses the three mimoagent white-box loops in
`rtlcodingagent/harness/harness_registry.py` (`mimocode-agent`, `codex-agent`, `cc-agent`).

## License

MIT - see [LICENSE](LICENSE). Referenced model weights keep their own licenses
(see `docs/model-selection.md`).
