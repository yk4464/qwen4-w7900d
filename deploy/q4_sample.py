"""云机持续保留近五分钟的数值曲线，有读者时才发送监控流。"""
import asyncio
import base64
import collections
import json
import statistics
import time
import zlib
from q4_relay import guard_downstream, send

INTERVAL = 0.35


def window(history, sample):
    # 当前点直接反映本次采样。较早的点合并为每 1.4 秒一个，保留五分钟趋势。
    history.append(sample)
    while history and history[0][0] < sample[0] - 302:
        history.popleft()
    items = list(history)
    keep = 36
    if len(items) <= 250:
        return items
    split = len(items) - keep
    buckets = {}
    for row in items[:split]:
        buckets.setdefault(int(row[0] / (INTERVAL * 4)), []).append(row)
    return [combine(rows) for rows in buckets.values()] + items[split:]


def combine(rows):
    if len(rows) == 1:
        return rows[0]
    cols = list(zip(*rows))
    def average(i):
        a = [v for v in cols[i] if v is not None]
        return round(sum(a)/len(a), 2) if a else None
    return [rows[-1][0], average(1), average(2), rows[-1][3], max(cols[4]),
            average(5), rows[-1][6], average(7), average(8)]


class Feed:
    def __init__(self, collector, uploads):
        self.collector = collector
        self.uploads = uploads
        self.history = collections.deque(maxlen=905)
        self.changed = asyncio.Condition()
        self.version = 0
        self.latest = None
        self.closed = False

    def snapshot(self, uploads):
        record = self.collector.snapshot()
        rates = [r["tps"] for r in record["active"] if r["tps"] is not None]
        point = [
            round(record["ts"], 3), record["tps"], record["prefillTps"], record["running"],
            record["waiting"], record["gpu"], record["kvPct"],
            round(statistics.median(rates), 2) if rates else None, record["queueMs"],
        ]
        record.update(history=window(self.history, point), upload=uploads, intervalMs=round(INTERVAL * 1000))
        return json.dumps(record, allow_nan=False, separators=(",", ":")).encode()

    async def collect(self):
        # 读取引擎和日志时让出网关事件循环。只保留最新快照，慢连接直接跳到最新帧。
        failures = 0
        while True:
            started = time.monotonic()
            try:
                data = await asyncio.to_thread(self.snapshot, self.uploads.copy())
            except Exception as exc:
                failures += 1
                if failures in (1, 5) or failures % 60 == 0:
                    print("监控采样失败", type(exc).__name__, flush=True)
                data = None
            else:
                if failures:
                    print("监控采样已恢复", flush=True)
                failures = 0
            async with self.changed:
                self.latest = data
                self.version += 1
                self.changed.notify_all()
            interval = 1 if failures else INTERVAL
            await asyncio.sleep(max(0.035, started + interval - time.monotonic()))

    async def start(self, app):
        self.task = asyncio.create_task(self.collect())

    async def stop(self, app):
        async with self.changed:
            self.closed = True
            self.changed.notify_all()
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def stream(self, req):
        async with guard_downstream(req):
            return await self._stream(req)

    async def _stream(self, req):
        from aiohttp import web
        headers = {"Content-Type": "text/event-stream; charset=utf-8",
                   "Cache-Control": "no-cache, no-store, no-transform", "X-Accel-Buffering": "no"}
        compressor = None
        if req.headers.get("X-Q4-Stream") == "deflate-v1":
            headers["X-Q4-Stream"] = "deflate-v1"
            compressor = zlib.compressobj(level=3)
        response = web.StreamResponse(headers=headers)
        await send(req, response.prepare(req))
        last = 0
        try:
            while req.transport is not None and not req.transport.is_closing():
                async with self.changed:
                    await self.changed.wait_for(lambda: self.version != last or self.closed)
                    if self.closed:
                        break
                    last, data = self.version, self.latest
                if data is None:
                    await send(req, response.write(b'event: offline\ndata: {"error":"loading"}\n\n'))
                    continue
                if compressor:
                    data = base64.b64encode(compressor.compress(data) + compressor.flush(zlib.Z_SYNC_FLUSH))
                await send(req, response.write(b"data: " + data + b"\n\n"))
        except (ConnectionError, TimeoutError):
            # 关闭或隐藏页面时浏览器会主动断开。
            pass
        return response
