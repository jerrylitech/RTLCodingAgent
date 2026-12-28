
# 模型选型

## 默认学生模型：Qwen3.5-9B 4-bit QLoRA

`sft.yaml` 与 `grpo.yaml` / `dapo.yaml` 的默认学生基座是 **`Qwen/Qwen3.5-9B`**（稠密模型，原生支持
`enable_thinking` 与 `<think>` 特殊 token）。`model.path` 写标准 HuggingFace 模型 id，量化配置单独放
（`quantization: 4bit`、`quant_method: bnb`）。默认学生不再用 Qwen2.5-Coder：它没有原生思考模式，
仅靠 chat template 开关也无法长出可靠的思考通道。

三个候选学生方案的对比：

| 候选方案 | 思考模式 | SFT 训练显存粗估 | 推理 / 本地开发 | 结论 |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B` 4-bit QLoRA | 原生混合思考 | 4-bit 权重约 5.5-6 GB，加 LoRA 梯度/优化器与激活共约 12-18 GB（开梯度检查点单张 24 GB 卡可放） | 训练后合并 LoRA 为 bf16（`make sft-merge`，权重约 18-20 GB）供 vLLM `--reasoning-parser qwen3 --language-model-only` 加载；Mac 有现成的 `mlx-community/Qwen3.5-9B-4bit` | **选为默认**：三者中推理上限最高，直接对齐 Qwen3 思考/工具 parser，训练显存最省 |
| `Qwen/Qwen3.5-4B` BF16 + LoRA | 原生混合思考 | bf16 权重约 8 GB，加 LoRA 状态与激活约 15-24 GB（若不做 LoRA 而做全参 bf16，权重+梯度+AdamW 约 48 GB，加激活约 48-60 GB） | bf16 权重约 8-9 GB，vLLM 同一 `qwen3` parser | 可作为轻量备选，但 RTL 推理上限低于 9B |
| `MiMo-V2.6-Distill-Qwen-9B` 4-bit QLoRA | 沿用 MiMo 蒸馏思考/工具格式（`<tool_call><function=...>` 风格） | 4-bit QLoRA 占用相近（约 12-18 GB） | 基于 `Qwen/Qwen3.5-9B` 在 MiMo 生成 agentic token 上 SFT（MIT）；多模态包装类 `Qwen3_5ForConditionalGeneration`（带 `vision_config`）；chat template 是独立 `chat_template.jinja` 文件而 `tokenizer_config.json` 里没有 `chat_template` 键（用 ms-swift/vLLM 前先确认模板被正确加载）；官方推荐 SGLang `--reasoning-parser mimo`（推荐解码 `temp 0.6, top_p 0.95, top_k 20`，不影响 Pass@8 分级固定的 `0.8/0.8`）；Mac 需用 `mlx_lm.convert` 自行转换（无现成 `mlx-community` 4bit 快照） | 作为备选记录：更看重 MiMo agentic 轨迹风格时选它，代价是推理模板与 parser 与默认 Qwen3.5 链路不同 |

默认 SFT 走 4-bit QLoRA（`make train-sft` 输出到 `artifacts/ckpt/sft-qlora`，`lora_rank: 32`、
`lora_alpha: 64`、`target_modules: all-linear`）。RL 前执行 `make sft-merge` 把 adapter 合并成 bf16
权重到 `artifacts/ckpt/sft`（即 RL 配置中的 `model.path`），让 vLLM rollout 直接加载标准 bf16 权重，
SFT 与 RL 共用同一套 chat template。`make train-sft-pro`（`SFT_MODE=full`）保留 ms-swift ZeRO-3 全参
SFT 开关，用于扩展线大模型。

## 双线扩展基座策略（MiMo 家族）

下面的 MiMo Flash / Pro 双线是可选扩展基座与领域专家来源，不是 `sft.yaml` 里默认的 `model.path`。
工业后训练在同一数据与 harness 上跑"快速验证线 + 正式生产线"。本仓库用同一开源家族镜像该结构：

| 线 | 基座 | 规格 | 许可证 | 角色 |
|---|---|---|---|---|
| 扩展迭代线（可选） | `XiaomiMiMo/MiMo-V2.6-Flash` | 310B MoE / 15B 激活，1M ctx，混合思考 | MIT | 大 MoE 配置搜索、reward 消融 |
| 扩展生产线（可选） | `XiaomiMiMo/MiMo-V2.6-Pro` | 1.02T MoE / 42B 激活，1M ctx，omnimodal | MIT | 扩展线 SFT/RL 交付；可选 RL 后 MOPD 专家教师 |

理由：agentic 导向家族、原生工具使用与混合思考；MIT 权重使基座及其输出均可合规蒸馏；MoE
激活参数量使 rollout 成本正比于激活而非总参数。HF revision 于 kickoff 时 pin；
`model.path` / `actor_rollout_ref.model.path` 换线不改代码。

## Pro 与 Flash 的关系

同家族兄弟，**并非**官方父子蒸馏血缘：

- 共享 V2.6 主干：混合 SWA/全局注意力（窗口 128、5:1）、无共享专家的稀疏 MoE FFN
  （Flash 256 专家 / 激活 8，Pro 384 / 8）、MTP 式投机解码器、中期训练后 1M 上下文
  （V2.6 技术报告）。
- 各自独立预训练：V2.6-Flash 48T token（26T 文本 + 22T 全模态），V2.6-Pro 30T（27T + 3T）；
  更早的 MiMo-V2-Flash 报告描述其自身 27T、309B/15B 的训练。两者随后并行经历 agent 为中心的
  中期训练与大规模异步 RL。
- 官方能力融合方式是 MOPD / MOPD2：领域专化教师以 token 级 KL reward 监督学生 on-policy
  rollout。官方对外蒸馏的例子是 `MiMo-V2.6-Distill-Qwen-9B`（在 77.4B MiMo 生成 token 上
  SFT，其中 27.2B 为 loss token）。
- 因此我们的 Pro -> Flash 自蒸馏是主动的后训练选择，而非对官方血缘的断言：离线视图
  （spec/TB/TIR/CoT）加可选的 RL 后 MOPD（默认关闭，见 `docs/training-objectives.zh.md`）。双方权重均 MIT，合规干净。

## 教师 tiers（构造上即蒸馏合规）

| Tier | 模型 | 许可证 | 用途 |
|---|---|---|---|
| 难题 SFT 教师（云端默认） | 阿里云百炼 `qwen4-max`（主）、`qwen3.7-plus`（备），经 `HARD_TEACHER_MODELS` 配置 | 百炼 API 服务条款；`DASHSCOPE_API_KEY` | Pass@8 难题 train 任务的开思考教师轨迹（`rtlcodingagent/data/teacher_sft.py`）；Icarus + Verilator 双仿真通过才保留，所有教师解不出的题丢弃 |
| 家族旗舰 | `MiMo-V2.6-Pro` | MIT | Pro -> Flash 自蒸馏：离线 spec/TB/TIR 视图**与**可选 RL 后 MOPD 教师（`rtlcodingagent/train/on_policy_distillation.py`） |
| 跨家族代码 frontier | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | Apache-2.0 | spec 反向、TB 正向 |
| 推理备选 | `Qwen/Qwen3-235B-A22B-Thinking-2507` | Apache-2.0 | 可选轨迹教师消融（经 `TEACHER_MODEL` / `HARD_TEACHER_MODELS`） |
| 闭源 frontier（GPT-5.x / Claude Opus 4.x / Gemini 3 Pro） | API 条款 | **默认不允许蒸馏** | 仅作 eval judge / spec critic；或**仅在签署企业蒸馏协议后**作训练数据教师 |

闭源 GPT / Claude / Gemini API 条款普遍禁止用输出训练竞争模型，故默认排除出训练数据生成。阿里云
百炼 Qwen 教师按百炼模型服务条款用于难题教师 SFT；放大生成规模前请按当前账号适用的百炼条款核对。
表中开源权重 frontier 仍是许可证干净的标注与消融教师。

## 思考模式

- MiMo V2 家族支持混合思考（Flash 有文档）：rollout 可开关思考。因此轨迹蒸馏捕获的是**领域
  推理深度与轨迹质量**而非能力本身；thinking-on/off rollout 消融分离其贡献。
- 默认学生 `Qwen/Qwen3.5-9B` 原生支持思考模式（`enable_thinking`；SFT `messages` 中的
  `reasoning_content` 由模型自带 chat template 渲染进 `<think>`）。学生本地 rollout 传
  `chat_template_kwargs: {"enable_thinking": true}`；云端百炼教师传请求顶层
  `extra_body={"enable_thinking": True}`。vLLM 服务经 `launch_vllm.sh` 启动，默认带
  `--reasoning-parser qwen3` 与 `--language-model-only`（纯文本加载，可用 `LANGUAGE_MODEL_ONLY=0`
  关闭）。SFT 把思考放在 `reasoning_content`、最终 RTL 放在 `content`；RL rollout 默认保持思考开启。
  Qwen2.5-Coder 仅支持非思考模式，不作默认思考学生或默认标注教师。

## Profiles

- **production profile（默认）**：上述基座与教师；集群假设见下。
- **smoke / 本地测试 profile**：`data/smoke/smoke_profile.yaml` 中 `model_id: Qwen/Qwen3.5-9B`
  （`quantization: 4bit`，端点环境变量 `SMOKE_MODEL_BASE_URL`）；学生服务用
  `MODEL=Qwen/Qwen3.5-9B` 启动 `launch_vllm.sh`；难度分级脚本读 `STUDENT_BASE_URL`（`STUDENT_MODEL=Qwen/Qwen3.5-9B`）。
  标注 / SFT 视图教师默认取百炼 `DASHSCOPE_COMPATIBLE_BASE_URL` 上 `HARD_TEACHER_MODELS` 的第一个模型
  （可用 `TEACHER_MODEL` 覆盖）。仓库 `.env` 本地 test 用 Pass@3（`DIFFICULTY_SAMPLES=3`，`0.8`/`0.8`：
  0/3 难、1-2/3 中、3/3 易）；不设覆盖时代码默认 Pass@8，`DIFFICULTY_LOCAL_TEST=1` 跑 Pass@2 冒烟。

## 集群与预算假设（纸面方案，不执行）

- Flash 线：16x H100-80G（2 节点）FSDP/EP rollout+训练；教师各 8x H100 vLLM 或 API。
- Pro 线：64x H100-80G（8 节点）Megatron EP/TP/PP；RL 2-3 轮、每轮约 2-4k H100 小时。
- MOPD（RL 后可选，默认关闭）：仅在 `MOPD_ENABLED=true` 时独立部署教师服务（Pro 约 16x H100 或 MXFP4 下 8x H100，或 API 教师）；开启时每轮约 1-2k H100 小时。
- rollout 预算 1e8-1e9 token（见 `docs/scale-and-units.zh.md`）；验证成本由递进 reward 与
  (code hash, constraints) 缓存约束。

## 检查点与模型管理

每次完成的训练或优化任务登记一条检查点记录：检查点 id、基座模型、阶段、优化器步数、
数据版本、评测门禁结果、产物路径与 SHA-256 摘要、状态。看板状态为 `superseded`、
`kept`、`promoted`、`canary`。晋升要求 eval gate 优于记录基线，并通过
`docs/eval-signoff.zh.md` 的开源流程 signoff 代理；`canary` 在切片上运行到流量门通过。
注册表保留当前晋升检查点与历史晋升检查点，用于一步回滚（`docs/ops-runbook.zh.md`）。

模型管理是一张表，每个检查点一行：状态、基座与许可、用途、训练数据版本、评测证据、
局限、安全门、产物摘要、负责人 / 状态。smoke 检查点标注仅验证接线，不是质量门。
行内记录实际跑了哪些检查：开源流程代理包括 Verilator lint、OpenSTA、coverage 与
双仿真一致性；不声称商业 DRC/LVS/ERC 或 golden STA。看板模型栏用这张模型管理表
呈现检查点注册表，不再拆成卡片布局。

## 消融开关

- 基座规模/线：Flash <-> Pro，经配置 path。
- 思考基座消融：Flash 上 thinking-on vs thinking-off rollout。
- 教师升级/备选：经 `TEACHER_MODEL` 或 `HARD_TEACHER_MODELS`（如兼容端点上的 `Qwen/Qwen3-235B-A22B-Thinking-2507`）。
- 学生备选消融：Qwen3.5-9B（默认）vs Qwen3.5-4B BF16+LoRA vs MiMo-V2.6-Distill-Qwen-9B QLoRA，
  固定 Pass@8 路由与组绑定混合 harness 组合。
- RL 后 MOPD 开关（默认关闭）：`MOPD_ENABLED=true make train-mopd` vs 默认 `make train-pipeline`；
  `OPD_TEACHER_MODEL` 换 endpoint 教师；RL 后跑 `make opd-audit` 评估 KL 差距再决定是否投入 MOPD 算力。
- smoke profile 用于廉价真实验证（见上）。
- RL 期间冻结 MoE router：MiMo-V2.6 报告（[arXiv:2610.11959](https://arxiv.org/abs/2610.11959)）
  报告的训练稳定器；候选消融，尚未成为配置旋钮。

选型由 eval gate 复核：任何基座或教师更换必须重跑 `make eval` 并优于记录基线方可晋升。