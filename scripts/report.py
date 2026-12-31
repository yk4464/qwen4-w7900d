"""从脱敏 CSV 复算统计值与解码速度图。仅使用本地文件。"""

import argparse
import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "requests.csv"
CHART = ROOT / "assets" / "readme" / "decode.svg"
SESSION_SOURCE = ROOT / "data" / "opencode_session.csv"
SESSION_CHART = ROOT / "assets" / "readme" / "long_context.svg"
FIELDS = (
    "engine", "input_tokens", "output_tokens", "decode_tps",
    "server_first_ms", "client_first_ms", "client_total_ms",
)
SESSION_FIELDS = (
    "step", "context_tokens", "new_input_tokens", "cache_read_tokens",
    "output_tokens", "reasoning_tokens", "total_gen_tokens",
    "ttft_ms", "decode_ms", "decode_tps", "finish", "note",
)


@dataclass(frozen=True)
class Sample:
    engine: str
    prompt: int
    output: int
    tps: float
    server_first: int
    client_first: int
    total: int


@dataclass(frozen=True)
class SessionStep:
    step: str
    context: int
    new_input: int
    cache_read: int
    output: int
    reasoning: int
    total_gen: int
    ttft_ms: int
    decode_ms: int
    tps: float
    finish: str
    note: str

    @property
    def is_cached(self) -> bool:
        return self.cache_read >= 16_384


def load():
    rows = []
    with SOURCE.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("CSV 字段不符")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"第 {line} 行列数不匹配")
            if row["engine"] not in ("solo", "batch"):
                raise ValueError(f"第 {line} 行引擎未知")
            prompt = int(row["input_tokens"])
            output = int(row["output_tokens"])
            server, first, total = (int(row[key]) for key in FIELDS[4:])
            tps = float(row["decode_tps"])
            if prompt < 16_384 or output <= 0 or not isfinite(tps) or tps <= 0:
                raise ValueError(f"第 {line} 行长度或速度无效")
            if min(server, first) < 0 or total < first:
                raise ValueError(f"第 {line} 行时长不一致")
            rows.append(Sample(row["engine"], prompt, output, tps, server, first, total))
    return rows


def describe(name, rows):
    inputs = [r.prompt for r in rows]
    outputs = [r.output for r in rows]
    rates = [r.tps for r in rows]
    print(f"{name}　{len(rows)} 次，解码中位数 {median(rates):.1f} TPS，"
          f"范围 {min(rates):.1f}–{max(rates):.1f}，超过 400 TPS 共 {sum(v > 400 for v in rates)} 次")
    print(f"  输入 {min(inputs):,}–{max(inputs):,}，输出 {min(outputs):,}–{max(outputs):,} token")
    print(f"  延迟中位数　服务端首 token {median(r.server_first for r in rows):,g} ms，"
          f"客户端首输出 {median(r.client_first for r in rows):,g} ms，"
          f"总耗时 {median(r.total for r in rows):,g} ms")


def scatter(rows, single):
    """横轴按真实输入量定位。标记不连线，也不对不同引擎做联合拟合。"""
    ink, muted, grid = "#17283B", "#53657A", "#D7E0E9"
    blue, orange = "#145CCE", "#B24E12"
    mid = median(r.tps for r in single)
    longest = max(rows, key=lambda r: r.prompt)
    highest = max(single, key=lambda r: r.tps)
    lowest = min(single, key=lambda r: r.tps)
    batch = [r for r in rows if r.engine == "batch"]
    left, right, top, bottom = 112, 1130, 122, 514
    xmax = (max(r.prompt for r in rows) // 10000 + 1) * 10000
    ymax = (int(max(r.tps for r in rows)) // 100 + 1) * 100

    def x(v):
        return left + v / xmax * (right - left)

    def y(v):
        return bottom - v / ymax * (bottom - top)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="615" '
        'viewBox="0 0 1200 615" role="img" aria-labelledby="title desc">',
        '  <title id="title">Qwen4 在 W7900D 上的输入长度与解码速度</title>',
        f'  <desc id="desc">{len(rows)} 次成功长请求。单路中位数 {mid:.1f} TPS。'
        f'最长输入 {longest.prompt:,} token，解码 {longest.tps:.1f} TPS。</desc>',
        '  <rect width="1200" height="615" rx="16" fill="#F8FAFD"/>',
        '  <g font-family="Segoe UI, PingFang SC, Microsoft YaHei, sans-serif" font-size="20">',
    ]

    def label(px, py, value, color=muted, anchor="start", size=20, weight=400):
        svg.append(f'    <text x="{px:.2f}" y="{py:.2f}" fill="{color}" text-anchor="{anchor}" '
                   f'font-size="{size}" font-weight="{weight}">{value}</text>')

    def line(x1, y1, x2, y2, color=grid, dashed=False):
        dash = ' stroke-dasharray="7 6"' if dashed else ""
        svg.append(f'    <path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" '
                   f'fill="none" stroke="{color}" stroke-width="1.6"{dash}/>')

    def marker(px, py, engine):
        if engine == "solo":
            svg.append(f'    <circle cx="{px:.2f}" cy="{py:.2f}" r="6.4" '
                       f'fill="{blue}" stroke="#FFFFFF" stroke-width="1.5"/>')
        else:
            svg.append(f'    <path d="M{px:.2f} {py-9:.2f} l9 9 -9 9 -9 -9 Z" fill="{orange}"/>')

    label(50, 62, "输入长度与解码速度", ink, size=33, weight=650)
    marker(710, 53, "solo")
    label(728, 60, f"Strata 单路（{len(single)}）", ink, weight=550)
    marker(925, 53, "batch")
    label(943, 60, f"Radiance 批量（{len(batch)}）", ink, weight=550)
    label(52, 102, "TPS", muted, size=18, weight=600)
    for v in range(0, ymax + 1, 100):
        line(left, y(v), right, y(v))
        label(left - 19, y(v) + 7, v, anchor="end")
    for v in range(0, xmax + 1, 10000):
        line(x(v), bottom, x(v), bottom + 6, muted)
        label(x(v), bottom + 34, f"{v:,}", anchor="middle", size=19)
    label((left + right) / 2, 589, "输入长度（token）", ink, anchor="middle", weight=550)
    line(left, y(mid), right, y(mid), blue, dashed=True)
    label(x(xmax * .70), y(mid) + 47, f"单路中位数 {mid:.1f}", blue, weight=600)
    for r in rows:
        marker(x(r.prompt), y(r.tps), r.engine)
    label(x(highest.prompt), y(highest.tps) - 17, f"{highest.tps:.1f}", blue, "middle", 21, 650)
    label(x(lowest.prompt), y(lowest.tps) + 30, f"{lowest.tps:.1f}", blue, "middle", 21, 650)
    for r in batch:
        label(x(r.prompt) + 17, y(r.tps) + 7, f"{r.tps:.1f}", orange, weight=650)
    px, py = x(longest.prompt), y(longest.tps)
    line(px, py - 12, px, py - 50, blue)
    line(px - 14, py - 50, px, py - 50, blue)
    label(px - 25, py - 75, f"最长输入 {longest.prompt:,}", ink, "end", 22, 600)
    label(px - 25, py - 23, f"{longest.tps:.1f} TPS", blue, "end", 23, 650)
    return "\n".join(svg + ["  </g>", "</svg>", ""])


def load_session():
    rows = []
    with SESSION_SOURCE.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != SESSION_FIELDS:
            raise ValueError("会话 CSV 字段不符")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"会话第 {line} 行列数不匹配")
            step = row["step"].strip()
            ctx, new_in, cache_read = (int(row[k]) for k in SESSION_FIELDS[1:4])
            out, rea, total_gen = (int(row[k]) for k in SESSION_FIELDS[4:7])
            ttft_ms, decode_ms = (int(row[k]) for k in SESSION_FIELDS[7:9])
            tps = float(row["decode_tps"])
            finish = row["finish"].strip()
            note = row["note"].strip()
            if not step or finish not in ("stop", "tool-calls", "interrupted"):
                raise ValueError(f"会话第 {line} 行步骤或结束状态无效")
            if min(ctx, new_in, cache_read, out, rea, total_gen, ttft_ms, decode_ms) < 0:
                raise ValueError(f"会话第 {line} 行存在负数")
            if ctx != new_in + cache_read or total_gen != out + rea:
                raise ValueError(f"会话第 {line} 行 token 合计不一致")
            if not isfinite(tps) or tps < 0:
                raise ValueError(f"会话第 {line} 行速度无效")
            if finish != "interrupted" and (ctx < 16_384 or total_gen <= 0 or decode_ms <= 0 or tps <= 0):
                raise ValueError(f"会话第 {line} 行完成步指标无效")
            if finish == "interrupted" and tps != 0.0:
                raise ValueError(f"会话第 {line} 行中断步速度应为 0.0")
            rows.append(SessionStep(
                step, ctx, new_in, cache_read, out, rea, total_gen,
                ttft_ms, decode_ms, tps, finish, note,
            ))
    return rows


def describe_session(rows):
    completed = [r for r in rows if r.finish != "interrupted"]
    cached = [r for r in completed if r.is_cached]
    interrupted = [r for r in rows if r.finish == "interrupted"]
    for label, grp in (("OpenCode 全部完成步", completed), ("其中 KV 缓存复用步", cached)):
        rates = [r.tps for r in grp]
        tot_gen = sum(r.total_gen for r in grp)
        tot_rea = sum(r.reasoning for r in grp)
        tot_dec = sum(r.decode_ms for r in grp)
        wtps = tot_gen / (tot_dec / 1000.0)
        print(f"{label}　{len(grp)} 步，解码中位数 {median(rates):.1f} TPS，"
              f"加权 {wtps:.1f} TPS，范围 {min(rates):.1f}–{max(rates):.1f}，"
              f"超过 400 TPS 共 {sum(v > 400 for v in rates)} 步")
        print(f"  TTFT 中位数 {median(r.ttft_ms for r in grp):,.0f} ms，"
              f"生成 {tot_gen:,} token（思考占比 {tot_rea / tot_gen * 100:.1f}%）")
    buckets = (
        ("<50k", lambda r: r.context < 50_000),
        ("50k–100k", lambda r: 50_000 <= r.context < 100_000),
        ("100k–150k", lambda r: 100_000 <= r.context < 150_000),
        ("150k–163k", lambda r: 150_000 <= r.context < 164_000),
        ("164k–193k", lambda r: 164_000 <= r.context < 200_000),
        ("200k–204.6k", lambda r: r.context >= 200_000),
    )
    print("  分段统计（纯解码已剥离工具耗时）：")
    for name, pred in buckets:
        grp = [r for r in completed if pred(r)]
        c_cnt = sum(r.is_cached for r in grp)
        tg = sum(r.total_gen for r in grp)
        td = sum(r.decode_ms for r in grp)
        tr = sum(r.reasoning for r in grp)
        rates = [r.tps for r in grp]
        print(f"    {name:11s}  {len(grp):2d} 步（复用 {c_cnt:2d}），"
              f"加权 {tg / (td / 1000.0):.1f} TPS，范围 {min(rates):.1f}–{max(rates):.1f}，"
              f"TTFT 中位 {median(r.ttft_ms for r in grp):,.0f} ms，"
              f"思考占比 {tr / tg * 100:.1f}%")
    longest = max(completed, key=lambda r: r.context)
    print(f"  最长完成步 {longest.step}：上下文 {longest.context:,} token，"
          f"解码 {longest.tps:.1f} TPS，TTFT {longest.ttft_ms:,} ms")
    for r in interrupted:
        print(f"  中断步 {r.step}：{r.note}，耗时 {r.decode_ms + r.ttft_ms:,} ms")


def long_context_scatter(rows):
    """绘制 OpenCode 完整 17k–204.6k 解码速度与 A39 中断边界。"""
    completed = [r for r in rows if r.finish != "interrupted"]
    cached = [r for r in completed if r.is_cached]
    cold = [r for r in completed if not r.is_cached]
    mid = median(r.tps for r in cached)
    highest = max(cached, key=lambda r: r.tps)
    lowest_cold = min(cold, key=lambda r: r.tps)
    longest = max(completed, key=lambda r: r.context)
    leak = next(r for r in completed if r.note == "tool_json_tag_leak")
    ink, muted, grid = "#17283B", "#53657A", "#D7E0E9"
    blue, orange, red = "#145CCE", "#B24E12", "#A61C1C"
    left, right, top, bottom = 112, 1130, 122, 514
    xmax, ymax = 210_000, 600

    def x(v):
        return left + v / xmax * (right - left)

    def y(v):
        return bottom - v / ymax * (bottom - top)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="615" '
        'viewBox="0 0 1200 615" role="img" aria-labelledby="title desc">',
        '  <title id="title">OpenCode 完整长上下文解码速度（17k–204.6k）</title>',
        f'  <desc id="desc">{len(completed)} 个完成步。{len(cached)} 个缓存复用步中位数 {mid:.1f} TPS。'
        f'最长完成步 {longest.context:,} token，解码 {longest.tps:.1f} TPS；A39 在 >204.6k 死循环中断。</desc>',
        '  <rect width="1200" height="615" rx="16" fill="#F8FAFD"/>',
        '  <g font-family="Segoe UI, PingFang SC, Microsoft YaHei, sans-serif" font-size="20">',
    ]

    def label(px, py, value, color=muted, anchor="start", size=20, weight=400):
        svg.append(f'    <text x="{px:.2f}" y="{py:.2f}" fill="{color}" text-anchor="{anchor}" '
                   f'font-size="{size}" font-weight="{weight}">{value}</text>')

    def line(x1, y1, x2, y2, color=grid, dashed=False, width=1.6):
        dash = ' stroke-dasharray="7 6"' if dashed else ""
        svg.append(f'    <path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" '
                   f'fill="none" stroke="{color}" stroke-width="{width}"{dash}/>')

    def marker(px, py, is_cached):
        if is_cached:
            svg.append(f'    <circle cx="{px:.2f}" cy="{py:.2f}" r="6.2" '
                       f'fill="{blue}" stroke="#FFFFFF" stroke-width="1.5"/>')
        else:
            svg.append(f'    <path d="M{px:.2f} {py-8.5:.2f} l8.5 8.5 -8.5 8.5 -8.5 -8.5 Z" '
                       f'fill="{orange}" stroke="#FFFFFF" stroke-width="1.2"/>')

    label(50, 62, "完整长上下文解码速度（OpenCode）", ink, size=31, weight=650)
    marker(665, 53, True)
    label(682, 60, f"缓存复用（{len(cached)}）", ink, weight=550)
    marker(860, 53, False)
    label(877, 60, f"冷启动/缓存重置（{len(cold)}）", ink, weight=550)
    label(52, 102, "TPS", muted, size=18, weight=600)
    for v in range(0, ymax + 1, 100):
        line(left, y(v), right, y(v))
        label(left - 19, y(v) + 7, v, anchor="end")
    for v in range(0, xmax + 1, 30_000):
        line(x(v), bottom, x(v), bottom + 6, muted)
        label(x(v), bottom + 34, f"{v:,}", anchor="middle", size=19)
    label((left + right) / 2, 589, "上下文长度（token）", ink, anchor="middle", weight=550)

    # 缓存复用中位数参考线
    line(left, y(mid), right, y(mid), blue, dashed=True)
    line(x(118_000), y(mid), x(118_000), y(mid) - 66, blue, width=1.4)
    label(x(118_000), y(mid) - 75, f"缓存复用中位数 {mid:.1f} TPS", blue, "middle", 18, 600)

    # A39 >204.6k 死循环中断边界
    stop_x = x(207_000)
    line(stop_x, top, stop_x, bottom, red, dashed=True, width=2.0)
    label(stop_x - 12, top + 28, "A39 &gt;204.6k 死循环中断", red, "end", 18, 650)
    label(stop_x - 12, top + 52, "151s · 0 字符正文", red, "end", 16, 400)

    # 绘制所有完成步（先画重置/冷启动，再画缓存复用，避免遮挡关键蓝点）
    for r in cold:
        marker(x(r.context), y(r.tps), False)
    for r in cached:
        marker(x(r.context), y(r.tps), True)

    # 最高点 A07
    label(x(highest.context), y(highest.tps) - 16, f"{highest.step} · {highest.tps:.1f}", blue, "middle", 18, 650)

    # 最低重置点 A30
    label(x(lowest_cold.context), y(lowest_cold.tps) + 30, f"{lowest_cold.step} · {lowest_cold.tps:.1f}", orange, "middle", 18, 650)

    # A27 160k 工具标签泄漏
    lx, ly = x(leak.context), y(leak.tps)
    line(lx, ly + 10, lx, ly + 74, muted, width=1.4)
    label(lx - 8, ly + 94, f"{leak.step} · {leak.context:,}", ink, "end", 17, 600)
    label(lx - 8, ly + 117, "工具标签泄漏（下轮恢复）", muted, "end", 16, 400)

    # A38 最长完成步
    px, py = x(longest.context), y(longest.tps)
    line(px, py + 10, px, py + 62, blue, width=1.4)
    label(px - 8, py + 84, f"{longest.step} · {longest.context:,}", ink, "end", 17, 600)
    label(px - 8, py + 107, f"{longest.tps:.1f} TPS", blue, "end", 18, 650)

    return "\n".join(svg + ["  </g>", "</svg>", ""])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    opts = cli.add_mutually_exclusive_group()
    opts.add_argument("--write-chart", action="store_true", help="从 CSV 重新生成 SVG")
    opts.add_argument("--check", action="store_true", help="核对仓库中的 SVG 与 CSV")
    args = cli.parse_args()
    rows = load()
    single = [r for r in rows if r.engine == "solo"]
    describe("Auto 成功长请求", rows)
    describe("其中单路", single)
    longest = max(rows, key=lambda r: r.prompt)
    print(f"最长输入 {longest.prompt:,}，输出 {longest.output:,}，解码 {longest.tps:.1f} TPS，"
          f"客户端首输出 {longest.client_first:,} ms，总耗时 {longest.total:,} ms")
    svg = scatter(rows, single)

    session_rows = load_session()
    describe_session(session_rows)
    session_svg = long_context_scatter(session_rows)

    if args.write_chart:
        CHART.parent.mkdir(parents=True, exist_ok=True)
        CHART.write_bytes(svg.encode("utf-8"))
        SESSION_CHART.write_bytes(session_svg.encode("utf-8"))
    if args.check:
        if not CHART.is_file() or CHART.read_text(encoding="utf-8") != svg:
            raise SystemExit("decode.svg 与 CSV 不一致，请运行 python scripts/report.py --write-chart")
        if not SESSION_CHART.is_file() or SESSION_CHART.read_text(encoding="utf-8") != session_svg:
            raise SystemExit("long_context.svg 与 CSV 不一致，请运行 python scripts/report.py --write-chart")
        print("两张图表与 CSV 均一致")


if __name__ == "__main__":
    main()
