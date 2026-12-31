# 测量条件与统计口径

[返回首页](../README.md)　[逐请求数据](../data/requests.csv)

## 样本

- 环境为单张 AMD W7900D 48 GB，OpenCode 经 Magpie 调用 Qwen4-35B-A3B Auto，长请求均为 `xhigh`。
- 样本来自同一段连续使用记录，按 HTTP 200、输入至少 16,384 个 token 筛选。共纳入 14 次请求。另有 1 次短请求（输入 474、输出 3）和 1 次 HTTP 499，未纳入 CSV 和统计。
- 逐条按实际引擎、输入总量、输出量与云端记录核对。CSV 保留原始顺序，未做去极值、插值或平滑。

| 引擎 | 权重标识 | 样本数 |
| --- | --- | ---: |
| Strata 单路 | `Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL` | 13 |
| Radiance 批量 | `Qwen4-35B-A3B-Uncensored` | 1 |

两套引擎共用同一张卡。Auto 在空闲时为首条请求等待 10 ms，若没有并发请求则走单路。窗口内有其他请求到达时，该组走批量。已有请求运行时，新到的 Auto 请求走批量。

## 计量

| CSV 字段 | 口径 |
| --- | --- |
| `engine` | 实际执行引擎，`solo` 对应 Strata，`batch` 对应 Radiance |
| `input_tokens` | 本轮完整输入长度 |
| `output_tokens` | 本轮生成长度，含思考和正文 |
| `decode_tps` | 引擎报告的生成阶段速度，单位为 token/s |
| `server_first_ms` | 服务端进入推理队列至首个 token，含排队和输入处理 |
| `client_first_ms` | 客户端发起请求至首次收到输出，可能为思考内容 |
| `client_total_ms` | 客户端发起请求至响应结束 |

各项中位数独立按请求等权计算。解码速度直接取服务端读数。客户端与服务端计时边界不同，客户端总耗时只覆盖本次请求，不累计请求之间的间隔。

## 复算

在仓库根目录使用 Python 3.10 或更高版本，无需第三方包。

```bash
python scripts/report.py --check
```

脚本读取 CSV，打印两组统计值和最长输入样本，并逐字核对 SVG。使用 `--write-chart` 可重新生成散点图。复算过程不访问网络或推理服务。
