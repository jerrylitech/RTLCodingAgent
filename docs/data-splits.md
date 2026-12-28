# Data splits

> 中文版: [data-splits.zh.md](data-splits.zh.md)

This document defines the split units, the fields used to describe tasks, the
internal benchmark layer, and which datasets may share rows across SFT, RL, optional
post-RL MOPD and evaluation.

## Architecture

```mermaid
flowchart TB
    subgraph TRAINABLE["Trainable pool"]
        raw["raw sources<br/>kind not eval_only"] --> verified["artifacts/verified.jsonl"]
        verified --> split["task_split.py<br/>group-level SHA-256, seed 42"]
        split --> manifest["artifacts/splits/manifest.json"]
        split --> train["train 95%"]
        split --> val["val 2.5%"]
        split --> test["test 2.5%"]
        train --> sft["SFT training set"]
        train --> rl["RL (medium) / optional MOPD prompts"]
        val --> select["checkpoint selection"]
        test --> iid["IID regression report"]
    end
    subgraph EVALONLY["Eval-only suites, excluded before split"]
        internal["internal benchmark<br/>curated, frozen, versioned"]
        external["external benchmark<br/>VerilogEval / RTLLM / CVDP"]
    end
    internal --> bmanifest["artifacts/benchmarks/internal/manifest.json"]
    internal --> gate["eval runner + promotion gate"]
    bmanifest --> gate
    external --> gate
    gate --> report["eval report<br/>slices + external suites"]
    internal -.->|"disjoint task IDs and split_group"| split
```

`test` is an IID regression slice from the same verified pool. It is not a
substitute for the internal benchmark: its size and slice mix follow the random
split, while the internal benchmark is curated, stratified and versioned.

## Split unit and manifest

`artifacts/verified.jsonl` is the canonical verified pool. `rtlcodingagent/data/task_split.py`
assigns every task one split with a deterministic SHA-256 bucket over `split_group` (falls back
to `id`), seed 42:

| Split | Share | Consumer role |
|---|---|---|
| train | 95% | SFT (hard-task teacher traces), RL rollouts (medium), optional post-RL MOPD prompts |
| val | 2.5% | checkpoint selection and early stopping |
| test | 2.5% | final IID regression and internal comparison; never used for tuning |

`rtlcodingagent/data/split.py` writes `artifacts/splits/manifest.json` with the seed, ratios,
counts and per-task `{split, source, module_scope, difficulty}`. Every downstream builder reads
the same assignment. A `split_group` keeps related tasks (same source, repo or design family)
in one split.

`artifacts/splits/manifest.json` schema:

| Field | Meaning |
|---|---|
| `policy` | `task-split-v1` |
| `seed` | deterministic split seed, currently 42 |
| `ratios` | `train` / `val` / `test` fractions |
| `counts` | number of groups per split |
| `task_ids` | map from task ID to `split_group`, used for disjointness checks |
| `assignments` | map from `split_group` to `{split, source, module_scope, difficulty}` |

The split manifest contains only trainable tasks. Internal benchmark tasks are
excluded before split and are registered in a separate manifest.

## Evaluation layers

| Layer | Source | Used for | Training use |
|---|---|---|---|
| val | verified split, 2.5% | checkpoint selection and early stopping | never trained |
| test | verified split, 2.5% | final IID regression and comparison | never trained, never tuned |
| internal benchmark | frozen `eval_only` registry | acceptance gate and capability slice reporting | excluded before split |
| external benchmark | VerilogEval / RTLLM / CVDP | cross-model comparison | never trained; fresh clone at eval |

## Module scope and empirical difficulty

The two fields are separate:

| Field | Values | Source | Stability |
|---|---|---|---|
| `module_scope` | `single-module`, `multi-module` | module declarations counted in RTL during normalize | deterministic from RTL |
| `difficulty` | `easy`, `medium`, `hard`, `unrated` | model pass rate or reward distribution | recomputed when evaluation evidence changes |

`rtlcodingagent/data/task_difficulty.py` applies these rules:

Curriculum routing (`classify_sample_difficulty(passes, samples)` and `difficulty_route`):

1. `rate = passes / samples`; `rate < 0.25` -> `hard` (`route: "sft"`), `rate > 0.75` ->
   `easy` (`route: "discard"`), otherwise -> `medium` (`route: "rl"`). Boundary `passes <= 0` is
   `hard`. On Pass@8 (`samples=8`, `temperature=0.8`, `top_p=0.8`): 0-1 passes hard, 2-6 medium,
   7-8 easy.
2. Local test mode (`classify_local_test_difficulty(passes, samples=2)`, `make grade-difficulty-local`):
   2 passes -> `easy` (discard from RL), 1 pass -> `medium` (RL), 0 passes -> `hard` (teacher SFT).
   Same rate bands, smaller sample count.
3. Without rollout or grading evidence the task stays `unrated` in `verified.jsonl` and the
   manifest; `grade_difficulty` writes empirical grades to `artifacts/difficulty/task_grades.json`,
   which `build_rl_task_pool.py` and `teacher_sft.py` treat as the ONLY difficulty source
   (plus explicit `student_difficulty` fallback). `trajectory_stats.json` holds teacher-model
   Pass@2 rollout stats and is never a fallback for student difficulty; ungraded tasks stay
   `unrated` and are excluded from the `RL_MEDIUM_ONLY=1` medium pool and from hard teacher SFT.

`classify_difficulty` (`pass_rate` 0.5 / 0.75 thresholds or `mean_reward` 0.75) remains a summary
helper for eval score distributions, not the curriculum router. Difficulty is never assigned from
structural labels such as cell size, module count or timing.

The standalone example task `data/examples/example/task.json` (`id: "example"`, `role: "example"`)
is outside the task split manifest by construction; it never receives a manifest `split` and is
excluded from train/val/test counts and from `summarize` routing totals.

## Internal benchmark layer

The internal benchmark is a curated, frozen `eval_only` suite that measures
acceptance slices independently from the random split:

- **Location**: `data/benchmarks/internal/tasks.jsonl` holds the curated task rows, with RTL
  and cocotb testbenches under `data/benchmarks/internal/rtl/` and
  `data/benchmarks/internal/tb/`. `artifacts/benchmarks/internal/manifest.json` is generated
  from those rows.
- **Isolation**: benchmark task IDs and `split_group` values never appear in
  `artifacts/verified.jsonl` or `artifacts/splits/manifest.json`, and never enter SFT, RL or MOPD.
- **Composition**: tasks are selected for coverage of `capability_slice`, `module_scope`,
  `difficulty`, source and checks (syntax, function, PPA). Each task carries golden RTL,
  testbench and PPA targets when applicable. The v1 seed ships six hand-authored RTL tasks
  (five single-module, one multi-module); their golden RTL passes both Icarus and Verilator
  under cocotb.
- **Frozen identity**: `benchmark_id` and `version` pin the suite; artifacts and task digests
  are recorded in the manifest. Changing tasks publishes a new version rather than editing a
  version in place.

### Lifecycle

```mermaid
flowchart LR
    curate["curate tasks<br/>golden RTL + TB + PPA"] --> verify["dual-sim verification<br/>+ signoff checks"]
    verify --> freeze["freeze tasks.jsonl<br/>benchmark v1"]
    freeze --> manifest["manifest.json<br/>slices + digests"]
    manifest --> disjoint["disjoint check<br/>against splits manifest"]
    disjoint --> gate["acceptance eval<br/>per-slice report"]
    gate --> rotate["retire v1<br/>publish v2"]
    freeze -.->|"never enters"| train["verified pool<br/>train / val / test"]
```

### Manifest design

`rtlcodingagent/data/internal_benchmark.py` builds and validates the manifest. `make
internal-benchmark` reads `data/benchmarks/internal/tasks.jsonl` (resolving optional
`rtl_file` and `tb_file` references relative to that directory), writes
`artifacts/benchmarks/internal/manifest.json`, and fails if any benchmark task ID or
`split_group` overlaps the split manifest. `rtlcodingagent/eval/benchmark_adapters.py`
exposes the tracked tasks as the `internal` suite for evaluation.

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

| Field | Meaning |
|---|---|
| `policy` | `internal-benchmark-v1` |
| `benchmark_id`, `version` | frozen suite identity reported with every eval |
| `role` | `acceptance_gate` |
| `eval_only`, `frozen` | invariants; benchmark rows are never training input |
| `counts` | slice counts for coverage review |
| `contamination` | 8-gram gate and the split manifest it was checked against |
| `tasks` | map from task ID to frozen task record |

Per-task fields:

| Field | Meaning |
|---|---|
| `task_id` | stable benchmark task ID |
| `split_group` | disjointness key against the training split |
| `source`, `license` | provenance and license record |
| `eval_only` | always `true` for internal benchmark tasks |
| `capability_slice` | reporting slice such as `rtl-gen`, `rtl-repair` or `tb-gen` |
| `module_scope`, `difficulty` | same semantics as the canonical sample schema |
| `checks` | acceptance checks: syntax, function and PPA where supported |
| `golden_rtl_sha256`, `tb_sha256`, `digest` | frozen artifact and task digests |

## Dataset responsibilities

| Dataset | Source | Train | Val | Test | Role |
|---|---|---|---|---|---|
| SFT | Pass@8-hard train tasks + cloud teachers (default); local Pass@2 plain views (fallback/local mode) | `artifacts/sft/teacher_hard/train.jsonl` -> `train_set.jsonl` | plain val (eval only in SFT default) | plain test (report only) | supervised imitation of verified thinking + RTL |
| RL | medium train tasks (`route: "rl"`) across group-bound `mimocode-agent` / `codex-agent` / `cc-agent` | `artifacts/rl/train.parquet` | `artifacts/rl/val.parquet` (0 rows until student-graded medium tasks exist) | `artifacts/rl/test.parquet` (read-only eval) | verifiable-reward optimization |
| MOPD (optional, default off) | post-RL student rollouts on RL / expert prompts | reuses post-RL RL prompts | `artifacts/rl/val.parquet` | read-only report | post-RL model merging via on-policy distillation |
| Internal benchmark | curated `eval_only` registry | none | none | none | acceptance gate and slice report |
| External benchmark | VerilogEval, RTLLM, CVDP | none | none | none | external comparability, fresh clone |

SFT views:

- `artifacts/sft/teacher_hard/train.jsonl` (default SFT source): cloud-teacher trajectories on
  Pass@8-hard train tasks only (`rtlcodingagent/data/teacher_sft.py`), with `reasoning_content`
  and final RTL. Tasks no teacher solves are dropped.
- `artifacts/sft/train.jsonl`, `val.jsonl`, `test.jsonl`: plain spec -> RTL messages.
- `artifacts/sft/trajectories/train.jsonl`: local rejection-sampled trajectory view built from
  train only (`build_sft_views.py`); Pass@8 or local Pass@2 per `sampling_settings`, kept only on
  dual-sim pass. Per-task counts and difficulty go to `artifacts/sft/trajectory_stats.json`.
- `artifacts/sft/train_set.jsonl`: the single SFT training input assembled by `SFT_DATA_MODE`
  (`teacher-hard` default, `local-pass2` combines plain train and the local trajectory view).

RL task rows carry the split label in `extra_info.instance_json.split` plus `module_scope`,
`difficulty` and `route`, and top-level `agent_name` rotating over `mimocode-agent`,
`codex-agent`, `cc-agent` (one harness shared by all rollouts of a GRPO group). By default
`RL_MEDIUM_ONLY=1` keeps only student-graded `difficulty == "medium"` tasks (for local Pass@2,
the medium band from `classify_sample_difficulty` on 2 samples is 1 pass, so local easy `2/2` and
hard `0/2` tasks are excluded from RL train). Unrated or teacher-graded tasks do not enter:
currently the medium RL parquet files have 0 rows until `make grade-difficulty` (Pass@`DIFFICULTY_SAMPLES`, 3 in repo `.env`) or
`make grade-difficulty-local` (Pass@2) is run on a served student endpoint. Canonical `val`/`test`
IDs are never used for RL training rows.

## Reuse matrix

| Rows | SFT | MOPD (optional) | RL | Benchmark | Rule |
|---|---|---|---|---|---|
| verified train tasks | reuses | reuses prompts via RL | reuses | no | allowed when manifest split is `train` |
| verified val tasks | no training update (eval only) | val prompts if MOPD enabled | val prompts (eval only) | no | read-only selection and monitoring |
| verified test tasks | no | report only | report only | no | no training, hyperparameter or checkpoint selection |
| SFT train views | - | no | no | no | generated only from SFT train |
| RL train prompts (medium) | no (RL uses medium; SFT uses hard teacher traces) | reused only after RL if MOPD enabled | source pool | no | MOPD (when enabled) consumes post-RL prompts by design |
| RL val/test | no | val only / test report only | val/test eval only | no | shared canonical IDs, never trained on |
| internal benchmark tasks | no | no | no | source pool | `eval_only`; disjoint IDs; never enters verified pool or split |
| external benchmark suites | no | no | no | source pool | `eval_only`; never enters verified pool or any split |

Allowed reuse:

- Optional post-RL MOPD reuses medium RL train prompts (and domain-expert prompt pools) only after
  RL. It has no separate labeled corpus; teacher token logprobs and the sandbox outcome reward
  provide supervision.
- SFT and RL draw from the same canonical train split but different difficulty buckets by default:
  SFT imitates cloud-teacher traces on student-graded `hard` tasks, RL optimizes rollouts on
  student-graded `medium` tasks with group-bound mixed harnesses. Their buckets and shared split
  are recorded in the manifest and stats.
- SFT, RL and optional MOPD may evaluate on the same canonical val and test IDs. Those rows stay out
  of every training update.
- Model checkpoints from any stage can be evaluated on all internal and external benchmark
  suites. Reports carry the benchmark version and digest.
- `test` is reported as the IID regression slice alongside internal benchmark slices. Its
  result is never merged into the training pool or substituted for the internal benchmark.

Disallowed reuse:

- Internal and external benchmark tasks never enter `artifacts/verified.jsonl`, SFT views, RL
  pools or MOPD prompts, and neither does the `example` asset.
- Internal benchmark identity, slice labels or digests are never used to filter training data,
  tune hyperparameters or rerun checkpoint selection.
- A task assigned `val` or `test` never enters a training view, including trajectory
  sampling and its rejection filter.
- `test` tasks are never used for early stopping, hyperparameter search or data filtering.
- A task's split cannot change between SFT and RL builds; changing the seed requires rebuilding
  the manifest and re-reporting all evaluation slices.

## Checks before training

1. `artifacts/splits/manifest.json` exists and its counts match the verified pool.
2. No `split_group` or task ID appears in more than one split.
3. The SFT trajectory builder reads train tasks only; `make data` verifies kept/dropped
   counters per view.
4. RL `train`, `val`, `test` Parquet files carry the manifest split in
   `extra_info.instance_json`.
5. No `eval_only` row is present in `artifacts/verified.jsonl`; the split builder rejects such
   rows instead of assigning them a split.
6. When the internal benchmark is enabled, `artifacts/benchmarks/internal/manifest.json` exists
   with `eval_only: true`, frozen task digests and slice counts; `validate_disjoint` proves no
   benchmark task ID or `split_group` overlaps the split manifest. The v1 seed can be
   regenerated with `make internal-benchmark`.
7. Benchmark source entries stay `eval_only`; external suites are cloned fresh at eval time and
   the contamination gate remains clean (`docs/safety-playbook.md`).
