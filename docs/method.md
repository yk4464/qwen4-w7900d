# 硬件架构、优化配置与统计口径

[返回首页](../README.md)　[服务端 14 条数据](../data/requests.csv)　[OpenCode 39 步数据](../data/opencode_session.csv)

## 硬件与软件栈

- **GPU**：AMD Radeon PRO W7900D 48 GB（`gfx1100`，`Card Model: 0x744b`，96 CU，标称显存带宽 864 GB/s），可用显存约 47.98 GiB；双引擎共驻实测占用 **47.35 / 47.98 GiB**。
- **主机**：AMD EPYC 9334（32 核），主机内存 503 GiB。
- **环境**：ROCm 7.2.4（`clang-22` / `hipcc`），Python 3.12.3。

## 双引擎共驻架构

单卡同时常驻两套推理引擎，前置 `fast_dispatch.py` 网关（端口 18000）：

| 角色 | 引擎 | 对外模型标识 | 核心权重 | KV / 并发配置 |
| --- | --- | --- | --- | --- |
| 单路（`solo`） | 定制 Strata（移植自 XTX 96 CU 分支） | `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `Q3_K_XL`（标准 `pack`）+ 主存 `ngram-Q8_0` | `int8` KV，`max-context 270336`，`prompt-cache 4`，会话缓存 2048 MiB / 4 槽 |
| 批量（`batch`） | Radiance 2.14.0 | `Qwen4-35B-A3B-Uncensored` | `davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2` + `Dflash2-Uncensored-Agent` 草稿 | `i4r` KV，`max-model-len 270336`，`clients=46`，`batch=368`，关闭前缀缓存 |

Auto 路由规则（`Qwen4-35B-A3B-Auto`）：引擎空闲时为首条到达的请求等待 **10 ms**；窗口内无其他并发请求则送单路 Strata，否则或已有请求在运行时送批量 Radiance。由于两套引擎权重不同且 Radiance 侧关闭了前缀缓存，并发切流会触发重新 prefill，并可能引入轻微的输出风格差异。

## 单路核心优化项（对应部署配置 `64v`）

默认部署包（`bundle.json`）实际启用的单路关键策略如下（并非 FP16/BF16 无损）：

1. **量化与权重放置**：使用 `Q3_K_XL` 主干与标准专家目录（`expert_pack="pack"`），21.76 GB 的 `ngram-Q8_0` 表驻留主机内存，避免挤占单卡显存。
   - *说明*：实验过程中另测过更激进的 `Q3_K_XXS`/`Q2_K` 混合专家包（`pack-xxs63-q2k`，约 10.89 GiB），虽可将批量共享缓存扩得更大，但实务题出现 2 次 16,384 token 截断且质量退步更明显，**未选为默认部署**。
2. **按层固定 MoE 专家路由裁剪**：启用 `STRATA_XTX_FIXED_K63=6`（对比原版参考值 `8`），逐层计划 `STRATA_XTX_FIXED_K63_PLAN="5555555556577757885888677756766666655555"`。40 层每层固定激活 **5–8 个专家**（5 专家 18 层、6 专家 9 层、7 专家 8 层、8 专家 5 层，均值 **6.00**），以换取显存带宽节省。
3. **投机解码**：加载官方稠密 MTP 草稿与 81,920 词双层草稿词表（`--spec 7`，`--spec-min-p 0.5`，`temperature=0.7`）。
4. **KV 与缓存**：`--kv int8`，`--max-context 270336`，`--prefill 2048`，`--conversation-cache-mib 2048`，`--conversation-cache-min-tokens 4096`。
5. **定制 HIP 内核与调度开关**：启用约 50 项 `STRATA_*` / `STRATA_XTX_*` 开关（含 `Q4_DENSE`/`Q4_PLANES`/`Q4_NIBBLE`、`Q4_T8_PLANE`/`EARLY`、`HEAD_REFINE`/`SUBSPACE`/`ROW`、`MTP_2TIER_VOCAB`/`SLIM`/`Q462`/`SINGLE62`/`GU_ORDER63`、`PF_SHARED62`/`HC62`/`GDN62`/`PF16_61`、`Q3_DOWN_DPP61`、`HC_TWO62`、`OUT_MEET`、`ROUTER59`、`DRAFT_SIGN59`、`ATTN_ALL_SHORT`、`SELECT_LONG` 等）。

> **已知未公开部分**：定制 Strata 补丁源码、内核实现与完整部署包未随本仓库发布。

## 两套数据集的统计口径

仓库内同时保存了两份来源不同、各自独立校验的脱敏 CSV，均未做去极值、插值或平滑：

### 1. `data/requests.csv`（服务端精确口径，14 条）

- 对应同一段 OpenCode 连续使用记录的前半段（`A01–A14`），按 HTTP 200、输入 ≥ 16,384 token 筛选；另有 1 次短请求（输入 474、输出 3）和 1 次 HTTP 499 未纳入。
- 字段：`engine`（`solo` / `batch`）、`input_tokens`、`output_tokens`（含思考和正文）、`decode_tps`（直接取服务端引擎报告的生成阶段速度）、`server_first_ms`、`client_first_ms`、`client_total_ms`。

### 2. `data/opencode_session.csv`（客户端全过程记录，39 步）

- 只读导出自同一段 OpenCode 会话（`A01–A39`，`variant: xhigh`，任务内容为多轮联网调研、文档核验与浏览器查价，不含代码开发/重构任务），不含对话原文、路径、URL 令牌或密钥。
- 口径：
  - `context_tokens = new_input_tokens + cache_read_tokens`；`total_gen_tokens = output_tokens + reasoning_tokens`。
  - 为剥离工具执行耗时（如网页抓取、浏览器操作），`ttft_ms` 取首个输出分片创建时间戳减去消息创建时间戳；`decode_ms` 取最后一个 `reasoning`/`text` 分片更新时间减去首个分片创建时间；`decode_tps = total_gen_tokens / (decode_ms / 1000)`。
  - 在与 `data/requests.csv` 重叠的 `A01–A14` 上，客户端与服务端 `decode_tps` 最大相对偏差为 **+1.02%**（`A07`：524.1 vs 518.8 TPS）。
- 特殊标记（`note` 列）：
  - `initial_batch`（`A01`）、`initial_solo`（`A02`）：会话初期冷启动。
  - `tool_json_tag_leak`（`A27`，`159,938` token）：同轮第 2 个搜索调用的 JSON 参数末尾混入 XML 闭合标签（`</parameter></function></tool_call>`）触发报错，下轮恢复。
  - `cache_reset`（`A29–A34`，`164k–193k`）：会话停顿约 4 分钟并伴随两次手动模型切换指令（未产生独立请求）后，`cache_read` 骤降至 5,616 再连续 5 步归零，触发全量 prefill（TTFT 27.7–120.1 秒）；其中 `A30–A33` 纯解码降至 120.6–246.2 TPS（客户端库无网关后端路由日志，未独立确认该时段是否切至批量引擎）。
  - `loop_interrupted_56k_reasoning`（`A39`，`>204,614` token）：面对未登录网页的“再调 API vs 直接回答”二选一边界，推理陷入 56,423 字符复读死循环、正文输出 0 字符，耗时 151.2 秒后被手动中止。

## 质量盲评与对照测试细目

来自 Codex 验收会话对同一 `64v` 部署配置的记录：

- **18 道混合题**（单路零缓存，`seed=742091, T=0.7`，共 44,414 out）：合计 408.4 TPS，中位 433.8 TPS，最低 346.0 TPS（12/18 >400 TPS）；9 道客观题严格通过 8/9（1 题算对但多写前缀）。
- **8 道实务题盲评**（`seed=651704, T=0.7`，零缓存，满分 24）：
  - 加速版 `64v`（421.7 TPS，最终字段 8/8）：**18/24**
  - 同卡原版 `Uncensored`（196.2 TPS，最终字段 7/8）：**20/24**
  - 同底座未裁剪八专家版（最终字段 8/8）：**21/24**
  - 加速版具体失分点：`kiosk`（SQL 次要解释错误，`COUNT(note)` 逻辑及 SQLite `WITH` 表述不严谨）、`glare`（混淆黑屏读数与反射量）、`shift_mix`（混淆实际值与假设值）、`moving_sum`（Minimal fix 示例代码语法与 `sum` 参数错误）、`room_minutes`（峰值查询漏算第 59 分钟）、`manual_focus`（`tabindex="-1"` 解释不严谨）。
- **46 路并发压测**（Radiance 批量引擎）：180 条整批 996.6 TPS；288 条（366,092 out，314.74 s）整批 **1,163.2 TPS**，288/288 自然结束无复读，单路中位 28.7 TPS、最低 18.9 TPS，TTFT 中位 225.8 ms / 最大 1,628.1 ms。
- **256K 单次长文检索**（零缓存）：单路实读 263,286 token（prefill 44.36 s = 5,935.4 TPS；117 out 解码 448.6 TPS；端到端 44.79 s）通过；批量实读 263,350 token（90 out，端到端 74.29 s）通过。
- **明确未测试项**：无 PPL（困惑度）、无标准公开基准（MMLU / HumanEval / LiveCodeBench / SWE-bench）、无拒答率量化对比、无 >76K 长上下文下持续数千 token 输出的批量稳定性测试。

## AI 自主优化说明

整套工程（Strata XTX 分支移植 W7900D 96 CU、按层专家裁剪规划、50 余项 HIP 内核与调度开关调试、双引擎同卡共驻与 Auto 网关、盲评测试、监控页与本仓库初始整理）均由 **GPT-6.3 Astra** 及其子代理自主完成。跨关联 Codex 会话累计消耗约 **17.67 亿 token**（其中前置探索会话 `01a2c81e` 含 287 个子代理约 13.87 亿 token；续写收尾会话 `01a2cd96` 含 24 个子代理约 2.38 亿 token；另有侧会话约 1.42 亿 token）。人工仅提供方向约束、运行确认与少数纠偏。

## 本地复算

在仓库根目录使用 Python 3.10 或更高版本，无需第三方包，不访问网络或推理服务：

```bash
python scripts/report.py --check
```

脚本读取两份 CSV，分别打印服务端 14 条与 OpenCode 39 步（含缓存复用步与分段统计）的汇总结果，并逐字节校验 `assets/readme/decode.svg` 和 `assets/readme/long_context.svg`。使用 `--write-chart` 可从 CSV 重新生成两张 SVG 图表。
