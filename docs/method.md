# 硬件配置、优化细节与统计口径

[返回首页](../README.md)　[完整长对话数据](../data/opencode_session.csv)　[服务端 14 条数据](../data/requests.csv)

## 硬件与软件环境

- **GPU**：AMD Radeon PRO W7900D 48 GB，架构 `gfx1100`，96 CU，标称显存带宽 864 GB/s，可用显存 47.98 GiB；双引擎共驻时实测占用 47.35 GiB。
- **主机**：AMD EPYC 9334 32 核，内存 503 GiB。
- **软件栈**：ROCm 7.2.4、`clang-22` / `hipcc`、Python 3.12.3。

## 双引擎共驻与分流

同一张显卡常驻两套引擎，前端由 `fast_dispatch.py` 网关监听 18000 端口：

| 角色 | 引擎 | 对外模型名 | 权重 | 主要参数 |
| --- | --- | --- | --- | --- |
| 单路 | 定制 Strata | `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` 的 `Q3_K_XL` 标准 `pack`，加主存 `ngram-Q8_0` | `int8` KV，最大上下文 `270336`，会话缓存 2048 MiB / 4 槽 |
| 批量 | Radiance 2.14.0 | `Qwen4-35B-A3B-Uncensored` | `davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2`，替换草稿为 `Dflash2-Uncensored-Agent` | `i4r` KV，最大上下文 `270336`，并发 46，批大小 368，关闭前缀缓存 |

使用 `Qwen4-35B-A3B-Auto` 时，空闲状态下的首条请求会等待 10 ms。窗口内没有其他并发请求就送往 Strata 单路；已有请求在运行或窗口内来了并发请求，就分流给 Radiance 批量引擎。两套引擎权重不同，且 Radiance 侧关闭了前缀缓存，并发切流会触发重新输入处理。

## 单路部署的关键改动

默认部署包 `bundle.json` 中实际启用的单路策略如下，属于有损加速方案：

- **权重与内存布局**：采用 `Q3_K_XL` 主干和标准专家目录 `expert_pack="pack"`，21.76 GB 的 `ngram-Q8_0` 表驻留主机内存。实验里另测过更激进的 `Q3_K_XXS` 与 `Q2_K` 混合专家包 `pack-xxs63-q2k`，但实务题里出现了 2 次 16,384 token 截断且质量退步更大，没有选为默认。
- **按层固定激活专家数**：启用 `STRATA_XTX_FIXED_K63=6`，参考值原为 8。逐层计划 `STRATA_XTX_FIXED_K63_PLAN` 为 `5555555556577757885888677756766666655555`，40 层中激活 5 个专家的 18 层、6 个的 9 层、7 个的 8 层、8 个的 5 层，均值 6.00。
- **投机解码**：加载官方稠密 MTP 草稿和 81,920 词双层草稿词表，参数为 `--spec 7`、`--spec-min-p 0.5`、`temperature=0.7`。
- **缓存与预填充**：`--kv int8`、`--max-context 270336`、`--prefill 2048`、`--conversation-cache-mib 2048`、`--conversation-cache-min-tokens 4096`。
- **定制内核开关**：启用约 50 项 `STRATA_*` 与 `STRATA_XTX_*` 开关，涉及 `Q4_DENSE`、`Q4_PLANES`、`Q4_NIBBLE`、`Q4_T8_PLANE`、`HEAD_REFINE`、`HEAD_SUBSPACE`、`MTP_2TIER_VOCAB`、`MTP_SLIM`、`MTP_Q462`、`MTP_SINGLE62`、`PF_SHARED62`、`PF_HC62`、`PF_GDN62`、`PF16_61`、`Q3_DOWN_DPP61`、`HC_TWO62`、`OUT_MEET`、`ROUTER59`、`DRAFT_SIGN59`、`ATTN_ALL_SHORT`、`SELECT_LONG` 等。

对应源码补丁、部署脚本和复现步骤已收录于 [patches/strata-w7900d.patch](../patches/strata-w7900d.patch)、[deploy/](../deploy/) 和 [docs/reproduce.md](reproduce.md)；预编译二进制包和模型权重未入库。

## 数据来源与统计口径

两份 CSV 独立保存、各自校验，均保留原始记录。

### `data/opencode_session.csv`

来自同一段 OpenCode `xhigh` 连续对话，共 39 轮，其中 38 轮完成、最后 1 轮因复读循环被手动中止。对话内容为联网调研、资料核验和浏览器查价，不含代码开发任务。

- `context_tokens` 等于 `new_input_tokens` 加 `cache_read_tokens`；`total_gen_tokens` 等于 `output_tokens` 加 `reasoning_tokens`。38 轮完成请求的思考 token 占比为 82.7%。
- 为了剔除网页抓取和浏览器操作的等待时间，`ttft_ms` 取首个输出分片创建时刻减去消息创建时刻；`decode_ms` 取最后一个思考或正文分片更新时刻减去首个分片创建时刻；`decode_tps` 按 `total_gen_tokens / (decode_ms / 1000)` 计算。
- `cache_read_tokens >= 16,384` 的 30 轮计为缓存复用轮，解码中位数 415.0 TPS，加权 410.2 TPS，首字延迟中位数 1,570 ms。
- 与 `data/requests.csv` 重叠的前 14 轮里，客户端与服务端的 `decode_tps` 最大相对偏差为 +1.02%。
- `note` 列标记了四个异常或状态节点：前两轮为冷启动；`159,938` token 处第 2 个搜索调用的 JSON 参数末尾混入 `</parameter></function></tool_call>` 闭合标签并报错，下轮恢复；`164k–193k` 区间停顿约 4 分钟并伴随两次未发请求的模型切换操作，导致缓存清空并触发全量重算，其中 4 轮解码降到 120.6–246.2 TPS，因客户端未保留网关路由日志，无法确认该时段是否切去了批量引擎；最后一轮超过 `204,614` token 后在未登录网页场景陷入 56,423 字符思考复读且无正文输出，151.2 秒后被手动中止。

### `data/requests.csv`

对应上述会话前半段 14 条成功长请求的服务端日志，按 HTTP 200 且输入不少于 16,384 token 筛选；另有 1 条 474 token 短请求和 1 条 HTTP 499 未计入。字段中 `decode_tps` 直接取服务端报告值，Strata 单路占 13 条，Radiance 批量占 1 条。

## 对照与并发测试明细

- **18 道混合题**：单路零缓存，`seed=742091`、`temperature=0.7`，总输出 44,414 token。合计 408.4 TPS，中位数 433.8 TPS，最低 346.0 TPS，12 题超过 400 TPS；9 道客观题严格通过 8 题，剩余 1 题算对但多写了前缀。
- **8 道实务题盲评**：零缓存，`seed=651704`、`temperature=0.7`，满分 24。加速版 421.7 TPS、最终字段 8/8、正文 18/24；同卡此前优化的 `Radiance` 分支 `Uncensored` 为 196.2 TPS、最终字段 7/8、正文 20/24，该对照本身已启用 `IQ4R-V4` 量化、`i4r` KV 和 `DFlash2` 投机解码等优化，并非未调优基线；同底座未裁剪八专家版最终字段 8/8、正文 21/24。加速版失分分布在 `kiosk` 的 SQL 次要解释、`glare` 的黑屏读数与反射量混淆、`shift_mix` 的实际值与假设值混淆、`moving_sum` 的示例代码语法与 `sum` 参数错误、`room_minutes` 的峰值查询边界漏算第 59 分钟，以及 `manual_focus` 的 `tabindex="-1"` 解释不严谨。
- **外部常规速度参考**：由于测试提示词和量化条件不同，以下公开数字仅作量级参考。[Radeon Arena 单卡 W7900 实测](https://radeon-arena.com/blog/model-qwen4-35b-a3b/) 中 `llama.cpp` 跑 `UD-Q4_K_M` 为 53.8 TPS，常规 `Radiance` 跑 `IQ4R-V4` 为 98.6 TPS；[Niko1221/Strata#9371](https://github.com/Niko1221/Strata/pull/9371) 中同代 `RX 7900 XTX` 常规 `Strata` 为 106.1–117.0 TPS。
- **46 路并发**：Radiance 批量引擎跑 180 条整批 996.6 TPS；跑 288 条合计 366,092 输出 token，整批 1,163.2 TPS，288 条全部自然结束，单路中位数 28.7 TPS，首字延迟中位数 225.8 ms，最大 1,628.1 ms。
- **256K 单次长文检索**：单路零缓存实读 263,286 token，预填充 44.36 秒，短输出 117 token 解码 448.6 TPS，端到端 44.79 秒通过；批量零缓存实读 263,350 token，短输出 90 token，端到端 74.29 秒通过。
- **尚未覆盖的测试**：未跑困惑度 PPL、公开标准榜单如 MMLU / HumanEval / LiveCodeBench / SWE-bench、拒答率量化对比，以及 76k 以上长上下文持续数千 token 输出的批量稳定性测试。

## 辅助说明

本项目使用 GPT-6.3 Astra 辅助优化推理。

## 本地复算

在仓库根目录使用 Python 3.10 及以上版本，不依赖第三方包，也不访问网络：

```bash
python scripts/report.py --check
```

该命令会读取两份 CSV，打印服务端 14 条和长对话 39 轮的汇总统计，并逐字节校验两张 SVG。加上 `--write-chart` 可从 CSV 重新生成图表。
