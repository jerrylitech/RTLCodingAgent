# Model selection

> 中文版: [model-selection.zh.md](model-selection.zh.md)

## Default student: Qwen3.5-9B 4-bit QLoRA

The default student for SFT and RL in `sft.yaml` and `grpo.yaml` / `dapo.yaml` is
**`Qwen/Qwen3.5-9B`** (dense, native `enable_thinking` with `<think>` tokens). `model.path` holds
the canonical HuggingFace id; quantization is configured separately (`quantization: 4bit`,
`quant_method: bnb`). Qwen2.5-Coder is not used as the default student because it has no native
thinking mode, and a non-thinking model cannot learn to use a reasoning channel just from chat
template flags.

Three candidate students were compared:

| Candidate | Thinking | Approx training memory (SFT) | Serving / local dev | Decision |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B` 4-bit QLoRA | native hybrid thinking | 4-bit weights ~5.5-6 GB + LoRA grads/optimizer + activations ~12-18 GB total (fits one 24 GB GPU with gradient checkpointing) | merge LoRA to bf16 (`make sft-merge`, ~18-20 GB weights) for vLLM `--reasoning-parser qwen3 --language-model-only`; prebuilt `mlx-community/Qwen3.5-9B-4bit` for Apple Silicon | **chosen default**: strongest reasoning ceiling of the three, standard Qwen3 thinking/tool parsers, lowest training memory |
| `Qwen/Qwen3.5-4B` BF16 + LoRA | native hybrid thinking | 4-bit not needed; bf16 weights ~8 GB + LoRA states + activations ~15-24 GB (full bf16 fine-tuning without LoRA would be ~48-60 GB) | bf16 weights ~8-9 GB on vLLM; same `qwen3` parsers | viable lightweight fallback, smaller RTL reasoning ceiling |
| `MiMo-V2.6-Distill-Qwen-9B` 4-bit QLoRA | thinking via MiMo distill template (`<tool_call><function=...>` style agentic tokens) | similar 4-bit QLoRA footprint (~12-18 GB) | SFT of `Qwen/Qwen3.5-9B` on MiMo-generated agentic tokens (MIT); multimodal wrapper class `Qwen3_5ForConditionalGeneration` with `vision_config`; ships standalone `chat_template.jinja` while `tokenizer_config.json` lacks `chat_template` (verify ms-swift/vLLM template loading explicitly); SGLang `--reasoning-parser mimo` recommended (generation defaults `temp 0.6, top_p 0.95, top_k 20`, distinct from fixed Pass@8 `0.8/0.8`); convert locally via `mlx_lm.convert` (no prebuilt `mlx-community` 4bit snapshot) | documented alternative when MiMo agentic trace style is preferred over native Qwen3.5 parser alignment |

SFT runs 4-bit QLoRA (`make train-sft` -> `artifacts/ckpt/sft-qlora`, `lora_rank: 32`, `lora_alpha: 64`,
`target_modules: all-linear`). Before RL, `make sft-merge` merges the adapter into bf16 weights at
`artifacts/ckpt/sft`, which is the `model.path` RL rollouts load in vLLM; this keeps rollout and
teacher/student prompts on one chat template and avoids serving 4-bit weights during RL.
`make train-sft-pro` (`SFT_MODE=full`) remains an ms-swift ZeRO-3 full-SFT switch for scale-up bases.

## Two-line scale-up strategy (MiMo family)

The MiMo Flash / Pro lines below are optional scale-up bases and domain-expert sources, not the
default `model.path` in `sft.yaml`. Industry post-training runs a fast validation line and a formal production line on the same
data and harness. This repository mirrors that with one open family:

| Line | Base | Specs | License | Role |
|---|---|---|---|---|
| scale-up iteration (optional) | `XiaomiMiMo/MiMo-V2.6-Flash` | 310B MoE / 15B active, 1M ctx, hybrid thinking | MIT | large-MoE config search and reward ablations |
| scale-up production (optional) | `XiaomiMiMo/MiMo-V2.6-Pro` | 1.02T MoE / 42B active, 1M ctx, omnimodal | MIT | scale-up SFT/RL deliverable; optional post-RL MOPD expert teacher |

Rationale: agentic-focused family with native tool-use and hybrid thinking; MIT weights make
both bases and their outputs distillation-clean; MoE active-parameter counts keep rollout
cost proportional to active params, not total params. Exact HF revisions are pinned at
kickoff; `model.path` / `actor_rollout_ref.model.path` switch lines without code changes.

## Pro <-> Flash relationship

Siblings in one family, **not** an official parent-child distillation lineage:

- Shared V2.6 backbone: hybrid SWA/global attention (window 128, 5:1 ratio), sparse MoE FFN
  without shared experts (Flash 256 experts / 8 active, Pro 384 / 8), MTP-style speculative
  decoder, 1M context after mid-training (V2.6 technical report).
- Independently pre-trained: V2.6-Flash on 48T tokens (26T text + 22T omnimodal), V2.6-Pro on
  30T (27T + 3T); the earlier MiMo-V2-Flash report describes its own 27T run at 309B/15B.
  Both then go through agent-centric mid-training and large-scale async RL in parallel.
- Official capability fusion is MOPD / MOPD2: domain-specialized teachers supervise student
  on-policy rollouts with token-level KL rewards. The official outward-distillation example
  is `MiMo-V2.6-Distill-Qwen-9B` (SFT on 77.4B MiMo-generated tokens, 27.2B loss tokens).
- Our Pro -> Flash self-distillation is therefore a deliberate post-training choice, not a
  claim about official lineage: offline views (spec/TB/TIR/CoT) plus optional post-RL MOPD (off by default)
  (`docs/training-objectives.md`). MIT on both weights makes it license-clean.

## Teacher tiers (distillation-permissive by construction)

| Tier | Model | License | Used for |
|---|---|---|---|
| hard-task SFT teacher (cloud, default) | Alibaba Cloud Model Studio `qwen4-max` (primary), `qwen3.7-plus` (fallback) via `HARD_TEACHER_MODELS` | Model Studio API terms; `DASHSCOPE_API_KEY` | Pass@8-hard train-task trajectories with thinking enabled (`rtlcodingagent/data/teacher_sft.py`); kept only after Icarus + Verilator pass, tasks unsolved by all teachers dropped |
| family flagship | `MiMo-V2.6-Pro` | MIT | self-distillation Pro -> Flash: offline spec/TB/TIR views **and** optional post-RL MOPD teacher (`rtlcodingagent/train/on_policy_distillation.py`) |
| cross-family code frontier | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | Apache-2.0 | spec reverse-generation, TB forward-generation |
| reasoning alternate | `Qwen/Qwen3-235B-A22B-Thinking-2507` | Apache-2.0 | optional trajectory teacher ablation via `TEACHER_MODEL` / `HARD_TEACHER_MODELS` |
| closed frontier (GPT-5.x / Claude Opus 4.x / Gemini 3 Pro) | API terms | **not distillation-permissive by default** | eval judge / spec critic only, or training-data teacher **only under an enterprise distillation agreement** |

Closed GPT / Claude / Gemini API terms generally forbid using outputs to train competing models,
so they are excluded from training-data generation by default. Alibaba Cloud Model Studio Qwen
teachers are used for the hard-task teacher SFT under Model Studio's service terms; review the
current Model Studio terms for your account before scaling data generation. Open-weights frontier
models remain the license-clean annotation and ablation teachers.

## Thinking mode

- MiMo V2 family supports hybrid thinking (documented for Flash): thinking can be toggled at
  rollout. Trajectory distillation therefore captures **domain reasoning depth and trace
  quality** from a frontier reasoner, not the capability itself; a thinking-on/off rollout
  ablation isolates the contribution.
- Default student `Qwen/Qwen3.5-9B` natively supports thinking mode (`enable_thinking`, rendered
  from `reasoning_content` in SFT `messages` by its chat template). Student rollout passes
  `chat_template_kwargs: {"enable_thinking": true}` on local vLLM; cloud DashScope teachers take
  top-level `extra_body={"enable_thinking": True}`. Served via `launch_vllm.sh` with
  `--reasoning-parser qwen3` (default) and `--language-model-only` (text-only serving; set
  `LANGUAGE_MODEL_ONLY=0` to disable). SFT stores `reasoning_content` on assistant messages and
  final RTL in `content`; RL rollout keeps thinking enabled unless `MIMOCODE_EXTRA_BODY` overrides it.
  Qwen2.5-Coder is non-thinking-only and is not used as the default thinking student or the
  default annotation teacher.

## Profiles

- **production profile (default)**: bases and teachers above; cluster assumption below.
- **smoke / local-test profile**: `model_id: Qwen/Qwen3.5-9B` (`quantization: 4bit`) in
  `data/smoke/smoke_profile.yaml` (`SMOKE_MODEL_BASE_URL`); student serving `MODEL=Qwen/Qwen3.5-9B`
  via `launch_vllm.sh`; difficulty grader endpoint `STUDENT_BASE_URL` (`STUDENT_MODEL=Qwen/Qwen3.5-9B`).
  Annotation/SFT-view teachers default to the first `HARD_TEACHER_MODELS` entry on
  `DASHSCOPE_COMPATIBLE_BASE_URL` (optional `TEACHER_MODEL` override). Repo `.env` grades local
  test with Pass@3 (`DIFFICULTY_SAMPLES=3`, `0.8`/`0.8`: 0/3 hard, 1-2/3 medium, 3/3 easy); code
  default is Pass@8 and `DIFFICULTY_LOCAL_TEST=1` runs a Pass@2 smoke.

## Cluster and budget assumption (paper plan, not executed)

- Flash line: 16x H100-80G (2 nodes) FSDP/EP rollout+train; teachers on 8x H100 vLLM each or API.
- Pro line: 64x H100-80G (8 nodes) Megatron EP/TP/PP; RL 2-3 runs at ~2-4k H100-hours each.
- MOPD (optional after RL, off by default): teacher(s) served separately only when `MOPD_ENABLED=true` (Pro ~16x H100 or MXFP4 8x H100, or an API teacher); ~1-2k H100-hours per run when enabled.
- Rollout budget 1e8-1e9 tokens (see `docs/scale-and-units.md`); verification cost bounded by
  the progressive reward and (code hash, constraints) caching.

## Checkpoint and model management

Every completed training or optimization run registers a checkpoint record:
checkpoint id, base model, stage, optimizer step, data release, eval gate
result, artifact path and SHA-256 digest, and status. Dashboard statuses are
`superseded`, `kept`, `promoted` and `canary`. Promotion requires the eval gate
to beat the recorded baseline and the signoff proxy in `docs/eval-signoff.md`
to pass; `canary` stays on a slice until traffic gates clear. The registry
retains the current promoted checkpoint plus prior promoted checkpoints for
one-step rollback (`docs/ops-runbook.md`).

Model management is one table with one row per checkpoint: status, base model
and license, intended use, training data release, eval evidence, limitations,
safety gates, artifact digest, and owner / status. A smoke checkpoint is
labelled wiring only and is not a quality gate. The row records exactly which
checks ran: the open-flow proxy covers Verilator lint, OpenSTA, coverage and
dual-simulator agreement; commercial DRC/LVS/ERC and golden STA are not
claimed. Dashboard Model renders the checkpoint registry as this model
management table, with no separate card layout.

## Ablation switches

- Base scale/line: Flash <-> Pro via config path.
- Thinking base ablation: thinking-on vs thinking-off rollout on Flash.
- Teacher upgrade/alternate: `TEACHER_MODEL` or `HARD_TEACHER_MODELS` (for example `Qwen/Qwen3-235B-A22B-Thinking-2507` via a compatible endpoint).
- Student alternative ablation: Qwen3.5-9B (default) vs Qwen3.5-4B BF16+LoRA vs
  MiMo-V2.6-Distill-Qwen-9B QLoRA, keeping Pass@8 routing and the group-bound harness mix fixed.
- Post-RL MOPD on/off (off by default): `MOPD_ENABLED=true make train-mopd` vs `make train-pipeline`;
  `OPD_TEACHER_MODEL` selects the endpoint teacher; run `make opd-audit` after RL before spending
  MOPD compute.
- Smoke profile for cheap real validation (above).
- MoE router freeze during RL: reported stabilizer in the MiMo-V2.6 report
  ([arXiv:2610.11959](https://arxiv.org/abs/2610.11959)); candidate ablation, not yet a
  config knob.

Selection is re-validated by the eval gate: any base or teacher swap must rerun `make eval`
and beat the recorded baseline before promotion.