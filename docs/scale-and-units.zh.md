
# 规模与单位

## 单位口径

三个单位、三种用途，绝不混用：

- **token** —— 训练与算力规模的主单位。loss、rollout 预算、GPU 成本都按 token 计；
  后训练规模对外只报 token。
- **条 / task** —— 池与漏斗的分母。数据质量率（去重、对齐、验证通过）按条计；RL 池按 task 计。
- **GB / TB** —— 存储、搬运、retention 的工程成本口径，**不用来宣称训练规模**。

全程换算基准：代码文本约 3.5 char/token，故 1 GB 文本 ~= 2.5-3e8 token；一条精选 RTL 样本
（spec + RTL + TB）~= 2-4k token。

## 各环节设计目标

| 环节 | 条 / task | token | 存储 | 备注 |
|---|---|---|---|---|
| ingest RTL 切片 | 1e6-1e7 files | 3e9-3e10 | 10-100 GB | The Stack v2 RTL 切片 + 仓库 clone；全量快照（TB 级）可选作分布式处理输入 |
| 开源 SFT 池合并 | 3.6e5 | 7e8 | ~3 GB | RTLCoder, CodeV, ScaleRTL, VeriThoughts, Mistral-Verilog, RTLRepo, expanded_rtlcoder |
| normalize + dedup | 3.0e5 | 6e8 | ~2.5 GB | 预期丢弃 15-20% |
| align + 长度过滤 | 1.5-2e5 | 3-4e8 | ~1.5 GB | 解析器对齐 ok 率目标 >= 80% |
| 双仿真验证 -> 精选 SFT | 2-5e4 | 0.5-1.5e8 | ~0.3 GB | 通过率 30-50%；3-4e5 次仿真 |
| Pass@8 难度分级 | 2-5e4 候选 task x G=8（temperature=0.8, top_p=0.8） | 学生侧生成约 1.6-4e8 token | ~0.5 GB | 通过率 <0.25 难、0.25-0.75 中、>0.75 易（舍弃）；本地测试 Pass@2 |
| 难题教师 SFT 轨迹 | 难题子集 x 每位云端教师最多 2 次尝试 | 教师侧生成约 0.5-2e8 token，仅留双仿真通过者 | ~0.3 GB | 百炼教师（`DASHSCOPE_API_KEY`）；所有教师解不出的题丢弃 |
| RL task 池（仅中等题） | 中等题子集（规划规模约 1-3e3 个 task） | - | ~50 MB | 每 task 带 TB + port_meta + PPA 约束，`agent_name` 取 `mimocode-agent` / `codex-agent` / `cc-agent`（组绑定） |
| RL rollouts | 1.5e5-6e5 completions | 2e8-8e8 | traces GB 级 | 300-1000 步 x 64 prompts x G=8 x ~1.5k tok；数百沙盒 CPU 小时 |
| 评测 | ~1e3 tasks x k=10-20 x 3-5 ckpt | 0.5-1.5e8 | ~GB | VerilogEval + RTLLM + CVDP 开源 split |
| telemetry 每 run | 1e6-1e7 spans | - | metrics 1-3 GB, logs 1-10 GB | retention：metrics 30d, traces 7d, logs 14d |

Headline：**SFT ~1e8 token、RL rollouts 1e8-1e9 token、总训练预算 2e8-1e9 token（亿级）**，
跑在百 GB 级存储流水线上。看板三单位并列展示，headline 用 token。