"""合并本机 Strata 与 Radiance 的数值指标，不转发凭据、请求标识、对话或原始日志。"""
from collections import deque
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import re
from statistics import median
import time


_NAMES = {
    "radiance:decode_tokens_total", "radiance:prefill_tokens_total",
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:request_queue_time_seconds_sum", "vllm:request_queue_time_seconds_count",
}
_DONE = re.compile(
    r"^I req \S+ done from \S+ finish=([a-z_]+) prompt=(\d+)"
    r"(?: \(cache (\d+)\))? gen=(\d+)(?: reason=(\d+))?"
    r" ttft=([\d.]+)s ([\d.]+) tok/s ([\d.]+)s\s*$"
)


def _round(value, places=2):
    return round(value, places) if type(value) in (float, int) and math.isfinite(value) else None


def _ratio(num, den, scale=100):
    return _round(scale * num / den) if num is not None and den and den > 0 else None


def _sum(a, b):
    return _round(a + b) if a is not None and b is not None else None


def _read(port, key, path):
    # 只读本机端口，不使用代理或跟随重定向。
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", path, headers={"Authorization": "Bearer " + key, "Accept": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"本机 {port} {path} 返回 HTTP {response.status}")
        return response.read()
    finally:
        conn.close()


def _metrics(data):
    result = {}
    for line in data.decode().splitlines():
        if not line.startswith(("vllm:", "radiance:")):
            continue
        name = line.partition("{")[0].partition(" ")[0]
        if name in _NAMES:
            value = float(line.rsplit(None, 1)[-1])
            if math.isfinite(value):
                result[name] = value
    return result


def _inputs(prompt, cached):
    return dict(prompt=prompt, cached=cached, cachePct=_ratio(cached, prompt),
                uncached=prompt-cached if prompt is not None and cached is not None else None)


def _solo_done(row):
    finish = row["finish"]
    if finish in ("cancel", "disconnect"):
        finish = "cancelled"
    if finish not in ("stop", "length", "tool_calls", "cancelled", "error"):
        finish = "other"
    return dict(engine="solo", finish=finish, output=row["output_tokens"], reasoning=None,
                ttft=_round(row.get("first_engine_token_s"), 3), tps=_round(row.get("decode_tok_s")),
                duration=_round(row["duration_s"], 3), **_inputs(row["prompt_tokens"], row.get("reused")))


class _Log:
    """按字节增量处理 Radiance 的完成行；短于一个采样周期的请求也会入表。"""

    def __init__(self, path):
        self.path = path
        self.identity = None
        self.offset = 0
        if path.is_file():
            st = path.stat()
            self.identity, self.offset = (st.st_dev, st.st_ino), st.st_size

    def read(self):
        try:
            f = self.path.open("rb")
        except FileNotFoundError:
            return []
        with f:
            st = self.path.stat()
            identity = (st.st_dev, st.st_ino)
            if self.identity != identity or self.offset > st.st_size:
                self.offset = 0
            self.identity = identity
            f.seek(max(self.offset, st.st_size - 256 * 1024))
            chunk = f.read()
            cut = chunk.rfind(b"\n") + 1
            self.offset = f.tell() - len(chunk) + cut
        rows = []
        for line in chunk[:cut].decode(errors="replace").splitlines():
            m = _DONE.match(line)
            if m:
                prompt = int(m[2])
                cached = int(m[3]) if m[3] is not None else None
                rows.append(dict(engine="batch", finish=m[1], output=int(m[4]),
                                 reasoning=int(m[5]) if m[5] else None, ttft=float(m[6]),
                                 tps=float(m[7]), duration=float(m[8]), **_inputs(prompt, cached)))
        return rows


class _Rates:
    def __init__(self):
        self.stamp = self.epoch = None
        self.counters = {}

    def record(self, epoch, current, stamp):
        dt = stamp - self.stamp if self.epoch == epoch and self.stamp is not None else 0
        diff = {}
        if 0 < dt <= 3:
            for name, value in current.items():
                old = self.counters.get(name)
                if value is not None and old is not None and value >= old:
                    diff[name] = value - old
        else:
            dt = None
        self.counters, self.stamp, self.epoch = current, stamp, epoch
        return dt, diff


class Collector:
    def __init__(self, solo_port, solo_key, batch_port, batch_key, state):
        self.solo = (solo_port, solo_key)
        self.batch = (batch_port, batch_key)
        self.log = _Log(Path(state) / "radiance-server.log")
        self.recent = deque(maxlen=40)
        self.solo_rates, self.batch_rates = _Rates(), _Rates()
        self.solo_head = None
        self.outputs = {}

    def _recent(self, solo):
        # 单路列表按新到旧排列。只在内部用请求标识划定增量边界。
        rows = solo["requests"]
        if rows:
            fresh = []
            for row in rows:
                if (row["time"], row["id"]) == self.solo_head:
                    break
                fresh.append(_solo_done(row))
            self.solo_head = (rows[0]["time"], rows[0]["id"])
            self.recent.extend(reversed(fresh))
        self.recent.extend(self.log.read())
        return list(reversed(self.recent))

    def snapshot(self):
        solo = json.loads(_read(*self.solo, "/metrics"))
        stamp = time.monotonic()
        stats = json.loads(_read(*self.batch, "/stats"))
        counters = _metrics(_read(*self.batch, "/metrics"))
        batch_stamp = time.monotonic()
        card = json.loads(_read(*self.batch, "/admin/fleet"))["cards"][0]
        mem = stats["cards"][0]
        live, totals = solo["live"], solo["totals"]
        solo_epoch, batch_epoch = totals["since"], stats.get("started_at")
        if ((self.solo_rates.stamp is not None and self.solo_rates.epoch != solo_epoch)
                or (self.batch_rates.stamp is not None and self.batch_rates.epoch != batch_epoch)):
            self.recent.clear()
            self.solo_head = None

        state = live["state"]
        running = int(state in ("reading", "generating"))
        prompt = live.get("prompt_total") or live.get("prompt_tokens")
        reused = live.get("reused")
        computed = live.get("prompt_read") if state == "reading" else prompt if state == "generating" else 0
        # 进度 PP 是已到达的位置，含已经复用的前缀。完成时引擎才把计数并入 totals。
        read = max(0, (computed or 0) - (reused or 0))
        solo_dt, sd = self.solo_rates.record(solo_epoch, dict(
            out=totals["output_tokens"] + (live.get("generated") or 0),
            read=totals["prompt_tokens"] - totals["reused"] + read,
        ), stamp)
        dt, diff = self.batch_rates.record(batch_epoch, counters, batch_stamp)
        solo_tps = _ratio(sd.get("out"), solo_dt, 1)
        batch_tps = _ratio(diff.get("radiance:decode_tokens_total"), dt, 1)
        solo_prefill = _ratio(sd.get("read"), solo_dt, 1)
        batch_prefill = _ratio(diff.get("radiance:prefill_tokens_total"), dt, 1)

        active, outputs = [], {}
        if running:
            decoding = state == "generating"
            active.append(dict(engine="solo", slot=1, state="decode" if decoding else "prefill",
                               computed=computed, output=live.get("generated"), age=_round(live.get("elapsed_s")),
                               ttft=None, tps=_round(live.get("tok_s")) if decoding else None,
                               avgTps=_round(live.get("tok_s_mean")) if decoding else None,
                               progress=_ratio(computed, prompt), **_inputs(prompt, reused)))
        for req in stats.get("requests", []):
            state = req["state"]
            if state == "done":
                continue
            slot = req.get("slot")
            ident = (slot, req["id"])
            prompt, cached = req.get("prompt"), req.get("cached")
            output, computed = req.get("output"), req.get("computed")
            speed = None
            if state == "decode" and output is not None:
                outputs[ident] = output
                prev = self.outputs.get(ident)
                if dt and prev is not None and output >= prev:
                    speed = _ratio(output - prev, dt, 1)
            active.append(dict(engine="batch", slot=slot + 1 if slot is not None and slot >= 0 else None,
                               state=state, computed=computed, output=output, age=_round(req.get("age_s")),
                               ttft=_round(req.get("ttft_s"), 3), tps=speed,
                               avgTps=_round(req.get("tps")) if state == "decode" else None,
                               progress=_ratio(min(computed, prompt), prompt) if computed is not None and prompt else None,
                               **_inputs(prompt, cached)))
        self.outputs = outputs
        active.sort(key=lambda r: (r["engine"] != "solo", r["slot"] or math.inf))
        recent = self._recent(solo)
        # 未报告缓存计数的完成记录不能当作零命中。
        known = [r for r in recent if r["cached"] is not None]
        prompt_sum = sum(r["prompt"] for r in known)
        cached_sum = sum(r["cached"] for r in known)
        queue_n = diff.get("vllm:request_queue_time_seconds_count")
        queued = live.get("queued") or 0
        def middle(key):
            values = [r[key] for r in recent if r[key] is not None]
            return _round(median(values), 3) if values else None

        return dict(
            ts=time.time(), uptime=_round(stats.get("uptime_s")),
            soloRunning=running, batchRunning=stats["running"], soloCapacity=1, batchCapacity=stats["max_num_seqs"],
            soloTps=solo_tps, batchTps=batch_tps, running=running + stats["running"],
            waiting=queued + stats["waiting"], inflight=running + queued + stats["in_flight"],
            capacity=1 + stats["max_num_seqs"], preemptions=stats["preemptions"],
            total=totals["requests"] + stats["total_requests"] if stats.get("total_requests") is not None else None,
            context=solo["engine"]["max_context"], kvUsed=stats["kv_tokens_used"], kvMax=stats["kv_tokens_max"],
            kvPct=_ratio(stats["kv_tokens_used"], stats["kv_tokens_max"]), kvEngine="batch",
            gpu=_ratio(card.get("busy"), 1), power=_round(card.get("power_w"), 1),
            temp=_round(card.get("temp_c"), 1), accept=_ratio(stats.get("draft_accept"), 1),
            soloAccept=_ratio(totals["drafts_accepted"], totals["drafts_offered"]),
            vramUsed=_round(mem["vram_used"] / 2**30), vramTotal=_round(mem["vram_total"] / 2**30),
            tps=_sum(solo_tps, batch_tps), prefillTps=_sum(solo_prefill, batch_prefill),
            queueCount=int(queue_n) if queue_n is not None else None,
            queueMs=_ratio(diff.get("vllm:request_queue_time_seconds_sum"), queue_n, 1000),
            cachePct=_ratio(diff.get("vllm:prefix_cache_hits_total"), diff.get("vllm:prefix_cache_queries_total")),
            prefillCount=sum(r["state"] == "prefill" for r in active),
            decodeCount=sum(r["state"] == "decode" for r in active),
            active=active, recent=recent, recentCount=len(recent), recentCacheCount=len(known),
            recentInput=prompt_sum, recentCached=cached_sum, missed=prompt_sum-cached_sum,
            recentCachePct=_ratio(cached_sum, prompt_sum), recentTtft=middle("ttft"), recentTps=middle("tps"),
        )
