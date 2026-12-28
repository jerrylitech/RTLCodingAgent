# Scale and units

> 中文版: [scale-and-units.zh.md](scale-and-units.zh.md)

## Units doctrine

Three units, three purposes, never mixed:

- **token** - the primary unit of training and compute scale. Loss, rollout budgets and GPU
  cost are token-denominated; post-training scale is reported in tokens.
- **sample / task** - the unit of pools and funnels. Data-quality rates (dedup, alignment,
  verification pass) are sample-denominated; RL pools are task-denominated.
- **GB / TB** - the unit of storage, transport and retention cost. Engineering cost only,
  never a claim about training scale.

Conversion constants used throughout: code text ~3.5 chars/token, so 1 GB text ~= 2.5-3e8
tokens; one curated RTL sample (spec + RTL + TB) ~= 2-4k tokens.

## Per-stage design targets

| Stage | samples / tasks | tokens | storage | notes |
|---|---|---|---|---|
| ingest raw RTL slice | 1e6-1e7 files | 3e9-3e10 | 10-100 GB | The Stack v2 RTL slice + repo clones; full snapshot (TB-class) optional as distributed-processing input |
| open SFT pool merge | 3.6e5 | 7e8 | ~3 GB | RTLCoder, CodeV, ScaleRTL, VeriThoughts, Mistral-Verilog, RTLRepo, expanded_rtlcoder |
| normalize + dedup | 3.0e5 | 6e8 | ~2.5 GB | expect 15-20% drop |
| align + length filter | 1.5-2e5 | 3-4e8 | ~1.5 GB | parser-based alignment ok-rate target >= 80% |
| dual-sim verify -> curated SFT | 2-5e4 | 0.5-1.5e8 | ~0.3 GB | 30-50% pass; 3-4e5 simulator runs |
| Pass@8 difficulty grading | 2-5e4 candidate tasks x G=8 (temperature=0.8, top_p=0.8) | ~1.6-4e8 student tokens generated | ~0.5 GB | pass rate <0.25 hard, 0.25-0.75 medium, >0.75 easy (discarded); local test Pass@2 |
| Hard-task teacher SFT trajectories | hard subset x up to 2 attempts per cloud teacher | ~0.5-2e8 teacher tokens, kept only dual-sim verified | ~0.3 GB | Alibaba Cloud Model Studio teachers (`DASHSCOPE_API_KEY`); tasks no teacher solves dropped |
| RL task pool (medium only) | medium subset (~1-3e3 tasks at scale) | - | ~50 MB | TB + port_meta + PPA constraints per task, `agent_name` in `mimocode-agent` / `codex-agent` / `cc-agent` (group-bound) |
| RL rollouts | 1.5e5-6e5 completions | 2e8-8e8 | traces ~GB | 300-1000 steps x 64 prompts x G=8 x ~1.5k tok; hundreds of sandbox CPU-hours |
| evaluation | ~1e3 tasks x k=10-20 x 3-5 ckpt | 0.5-1.5e8 | ~GB | VerilogEval + RTLLM + CVDP open split |
| telemetry per run | 1e6-1e7 spans | - | metrics 1-3 GB, logs 1-10 GB | retention: metrics 30d, traces 7d, logs 14d |

Headline: **SFT ~1e8 tokens, RL rollouts 1e8-1e9 tokens, total training budget 2e8-1e9 tokens
(hundred-million class)**, on a hundred-GB-class storage pipeline. The dashboard shows all
three units side by side; headlines use tokens.