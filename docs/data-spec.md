# Data specification

> 中文版: [data-spec.zh.md](data-spec.zh.md)

One sample carries everything both training paradigms need:

| Field | Type | Meaning |
|---|---|---|
| `id` | str | stable content-independent id |
| `source` | str | origin dataset / repo |
| `spec` | str | five-element instruction specification, reverse-generated from reference RTL by the teacher |
| `rtl` | str | reference (golden) RTL |
| `tb` | str | black-box testbench, forward-generated from reference RTL by the teacher |
| `tb_kind` | enum | `cocotb` (executable open-source) or `uvm` (generation track only) |
| `tb_quality` | object | testbench reliability gate result: Verilator branch/toggle coverage + mutation score |
| `is_filtered` | bool | SFT trajectory marker: kept only if dual-sim verified |
| `module_scope` | enum | `single-module` or `multi-module`, derived from RTL module declarations |
| `difficulty` | enum | `easy`, `medium`, `hard`, or `unrated`; main Pass@8 routing uses pass-rate bands (`<0.25` hard, `0.25-0.75` medium, `>0.75` easy), local Pass@2 uses 0/1/2 passes (`unrated` until graded); never from structure |
| `eval_pass_rate` | float | optional rollout pass rate used to derive difficulty |
| `eval_mean_reward` | float | optional mean reward used when pass rate is absent |
| `port_meta` | object | parsed ports: name, direction, width; strict spec/RTL/TB alignment |
| `ppa` | object | `{clock_ns, liberty, activity, area_um2, power_mw}` targets for the PPA reward layer |

`module_scope` and `difficulty` are independent fields. `module_scope` is structural and computed
during normalization; `difficulty` is empirical and only assigned after model rollouts or
evaluation. See `docs/data-splits.md` for the derivation rules and split manifest.

## Formats

- Pipeline intermediates: JSONL, one sample per line, UTF-8.
- SFT: `messages` format derived from the schema; task-level shared split 95 / 2.5 / 2.5,
  seed 42, frozen in `artifacts/splits/manifest.json` (`docs/data-splits.md`).
- RL: verl Parquet rows in the
  [MiMo-V2.6-RL-oss](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss) contract —
  `data_source`, `ability`, `agent_name`, `prompt`, `reward_model` (`ground_truth`, `style`),
  `extra_info` (`dataset_type`, `index`, `instance_id`, `instance_json`) — plus an ms-swift
  JSONL view converted from the same filtered pool. Both views are generated, never edited.
- Group-bound mixed-harness rows: `agent_name` rotates across `HARNESS_MIX = ("mimocode-agent",
  "codex-agent", "cc-agent")` in `rtlcodingagent/harness/harness_registry.py` (`mix[i % 3]` per row).
  verl repeats one dataset row `n` times for its GRPO group, so all `n` rollouts in a group share
  that row's harness, matching MiMo-V2.6 paper section 6.2 ("a single batch mixes several
  harnesses, with each training sample group bound to one harness"). Rows run mimoagent's white-box
  `MimocodeAgent` / `CodexAgent` / `CCAgent` loops from the
  [mimoagent](https://github.com/XiaomiMiMo/mimoagent) `mimo-oss` branch. `extra_info.instance_json` packs the
  per-instance environment (`cwd`, `docker_image`, `problem_statement`, port metadata, PPA
  targets) the way the released dataset packs its Docker instances; `reward_model.style`
  stays `rule` because the verifier is the sandbox, not a judge model. MiMo-V2.6-RL-oss has
  no RTL subset: we borrow the row/environment contract and verifier discipline, not its data.
  `instance_json` also records the routed `difficulty` and `route` (`rl` for medium rows).
- Example task asset: `data/examples/example/task.json` (`id: "example"`, `role: "example"`,
  top module `example_rr4`, `port_meta`, `difficulty_routing`) ships with golden RTL `example_rr4.v`
  and cocotb testbench `test_example_rr4.py` in the same folder. It is a fixed worked example for
  smoke checks and `python -m rtlcodingagent.data.grade_difficulty --example`, is never added to
  `verified.jsonl` or `artifacts/splits/manifest.json`, and `summarize` excludes `role == "example"`.

## SFT views (distillation)

Default SFT consumes **hard-task teacher trajectories** (`SFT_DATA_MODE=teacher-hard`). Main
difficulty grading uses Pass@8 on the student (`Qwen/Qwen3.5-9B`, `temperature=0.8`, `top_p=0.8`):
rate `<0.25` (0-1 passes) is `hard` and enters teacher SFT; rate `0.25-0.75` (2-6 passes) is
`medium` and enters RL; rate `>0.75` (7-8 passes) is `easy` and is discarded. Local tests use
Pass@2 (`DIFFICULTY_LOCAL_TEST=1` or `make grade-difficulty-local`): 2 passes easy, 1 medium,
0 hard. `classify_sample_difficulty` implements the pass-rate bands and
`classify_local_test_difficulty` implements the Pass@2 rule. Difficulty labels are **student-only**:
only `artifacts/difficulty/task_grades.json` (student `STUDENT_BASE_URL` rollouts) or explicit
`student_difficulty` count. Historical Pass@2 stats in `artifacts/sft/trajectory_stats.json` were
measured on teacher models and are never read as student difficulty (`resolve_task_difficulty`);
ungraded tasks stay `unrated` and `RL_MEDIUM_ONLY=1` produces an empty (0-row, schema-valid)
medium parquet pool until `make grade-difficulty` or `make grade-difficulty-local` runs.
CodeMidas-style hidden-verifier discipline also applies to rows: the reference testbench is
not exposed in the agent workspace by default (`EXPOSE_TESTBENCH=0`) and is injected only by
reward grading.

- **hard-task teacher trajectories (main, `teacher_sft.py`)**: train tasks graded `hard`
  (`route == "sft"`, `split == "train"`) are prompted to Alibaba Cloud Model Studio
  strong teachers (`HARD_TEACHER_MODELS`, default `qwen4-max`, fallback `qwen3.7-plus`) with
  `enable_thinking: True` and `DASHSCOPE_API_KEY` from the environment. Teachers run in order
  with attempt budgets (`--attempts-per-teacher` / `HARD_TEACHER_ATTEMPTS`, default 2 each) until
  `--samples-per-task` / `HARD_TEACHER_PER_TASK` (default 1) verified traces are collected.
  Only final RTL passing the task testbench on **both Icarus and Verilator** is kept; tasks no
  teacher solves are listed in `dropped_ids` and excluded. Assistant messages store thinking in
  `reasoning_content` and final RTL in `content` (Qwen3.5 chat template renders `<think>` from
  `reasoning_content`). Writes `artifacts/sft/teacher_hard/train.jsonl` and `stats.json`.
- **local Pass@2 trajectory view (`build_sft_views.py`, used in `local-pass2` mode or fallback)**:
  teacher/student rollouts sampled G times (default 8 in `sampling_settings` unless
  `DIFFICULTY_LOCAL_TEST=1` sets G=2), kept only when final RTL passes dual simulation. Thinking
  is enabled for reasoning models (`_thinking_enabled`). Writes
  `artifacts/sft/trajectories/train.jsonl` and `artifacts/sft/trajectory_stats.json`
  (per-task `passes`, `samples`, `difficulty`, `route`, `temperature`, `top_p`).
- **plain IFT**: spec -> RTL (`rtlcodingagent/data/split.py`).

`artifacts/sft/train_set.jsonl` is the SFT training set built by `build_sft_train_set.py`
according to `SFT_DATA_MODE` (`teacher-hard` default; falls back to local views with a warning
when `teacher_hard/train.jsonl` does not exist yet). `sft.yaml` runs 4-bit QLoRA on
`Qwen/Qwen3.5-9B` over this file (`make train-sft`, output `artifacts/ckpt/sft-qlora`).

## Golden code usage

Golden code in this repository means the sample's reference `rtl` plus the
black-box `tb` generated from it. It anchors data construction and verification;
it is not copied into training targets or compared for string similarity.

- The spec is reverse-generated from the reference RTL as a five-element Chinese
  instruction (`功能定义` / `接口契约` / `关键行为` / `关键约束` / `设计意图`), and the TB is
  forward-generated from the reference RTL.
- Funnel gate 5 keeps a sample only when its TB passes on the reference RTL
  under Icarus and Verilator with agreeing verdicts, Verilator branch/toggle coverage of the
  reference RTL meets `TB_COVERAGE_MIN`, and the TB kills enough operator mutants of the
  reference RTL to meet `TB_MUTATION_MIN` (`rtlcodingagent/data/tb_reliability.py`). Passing
  both simulators alone is not enough: a TB that asserts nothing would pass.
- Trajectory samples (both Pass@8 teacher SFT and local Pass@2 views) are kept only when the emitted
  RTL passes the same dual-simulator TB; Pass@8 pass rate (or Pass@2 pass count locally) sets routing.
- RL scores syntax, then per-test TB pass fraction under dual simulation, then
  PPA after `sim_pass`; there is no similarity reward to the golden RTL.
- The smoke golden patch is a recorded solution that exercises the reward ladder
  (reward 1.0, gate `ppa`); it is a wiring check, not a quality gate.
- Model cards and the open-flow signoff proxy state which checks ran; commercial
  DRC/LVS/ERC and golden STA are not claimed (`docs/eval-signoff.md`).

## Verification gates (funnel)

1. ingest: raw RTL / open pairs collected, storage and token counters recorded.
2. normalize: comment/whitespace normalization, port extraction, `module_scope` derivation.
3. dedup: exact SHA-256 then MinHash LSH (threshold 0.8).
4. align: parser-based port alignment between spec, RTL and TB; ok-rate reported per stage.
5. verify: dual-simulator self-equivalence (Icarus 4-state + Verilator 2-state). A sample is
   kept only if its TB passes on the reference RTL under both simulators with agreeing verdicts.
6. split: deterministic task-level train/val/test written to `artifacts/splits/manifest.json`
   and reused by SFT, RL and optional post-RL MOPD.

Every stage writes kept/dropped/token counters to `artifacts/funnel.duckdb` via `rtlcodingagent/data/funnel_counters.py`;
the dashboard renders the funnel from that table only, so published numbers are recomputable.

## PPA constraints

`ppa.liberty` names a liberty file shipped under `rtlcodingagent/sandbox/pdk/` (nangate45 / sky130).
`ppa.activity` is a SAIF/VCD path produced by simulation; absent activity means static
activity defaults, and the reward records which mode was used.