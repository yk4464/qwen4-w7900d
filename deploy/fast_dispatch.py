"""在本机按并发量分配聊天请求，响应由实际执行的引擎生成。"""
import asyncio
import hashlib
import json
import secrets
import time

import aiohttp
from aiohttp import web
from q4_relay import guard_downstream, send


AUTO_MODEL = "Qwen4-35B-A3B-Auto"
_SESSION = web.AppKey("session", aiohttp.ClientSession)
_CHAT_PATH = "/v1/chat/completions"


def _error(status, message, kind="invalid_request_error"):
    return web.json_response({"error": {"type": kind, "message": message}}, status=status)


async def _session(app):
    # 长上下文的预填充和生成可能持续很久，连接本机服务才需要短超时。
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=5),
        cookie_jar=aiohttp.DummyCookieJar(),
        auto_decompress=False,
    ) as session:
        app[_SESSION] = session
        yield


async def _forward(request, url, key, payload):
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json",
               "Accept-Encoding": "identity"}
    response = None
    try:
        async with guard_downstream(request):
            async with request.app[_SESSION].post(
                url, data=payload, headers=headers, allow_redirects=False, read_bufsize=16384
            ) as upstream:
                try:
                    names = ("Content-Type", "Content-Encoding", "Content-Length", "Retry-After")
                    outgoing = {name: upstream.headers[name] for name in names if name in upstream.headers}
                    outgoing["Cache-Control"] = "no-store"
                    outgoing["X-Accel-Buffering"] = "no"
                    response = web.StreamResponse(status=upstream.status, headers=outgoing)
                    await send(request, response.prepare(request))
                    async for chunk in upstream.content.iter_chunked(16384):
                        await send(request, response.write(chunk))
                    await send(request, response.write_eof())
                    return response
                finally:
                    # 中断时不能把未读完的推理连接放回连接池。
                    if not upstream.content.at_eof():
                        upstream.close()
    except asyncio.CancelledError:
        if request.transport is not None:
            request.transport.abort()
        raise
    except (aiohttp.ClientError, ConnectionError, TimeoutError):
        if response is None or not response.prepared:
            return _error(502, "推理服务连接失败", "server_error")
        # 已经发送响应头，直接断流让客户端识别中断，不能补写正常结束标记。
        if request.transport is not None:
            request.transport.abort()
        return response


def make_app(front_key: str, solo_key: str, batch_key: str, solo_model: str, batch_model: str,
             *, solo_port=18002, batch_port=18003, gather_ms=10, monitor_state=None) -> web.Application:
    """由启动器将此应用绑定到 127.0.0.1。"""
    keys = (front_key, solo_key, batch_key)
    if len(set(keys)) != 3 or any(
        not key or not key.isascii() or not key.isprintable() or " " in key for key in keys
    ):
        raise ValueError("前端和两套推理服务须配置三个独立的有效密钥")
    if any(type(port) is not int or not 1 <= port <= 65535 for port in (solo_port, batch_port)):
        raise ValueError("本机后端端口无效")
    models = (AUTO_MODEL, solo_model, batch_model)
    if len(set(models)) != 3 or not all(models):
        raise ValueError("自动、单路和批量模型名必须各不相同且非空")
    expected = "Bearer " + front_key
    backends = {
        "solo": (solo_model, f"http://127.0.0.1:{solo_port}{_CHAT_PATH}", solo_key),
        "batch": (batch_model, f"http://127.0.0.1:{batch_port}{_CHAT_PATH}", batch_key),
    }
    active = {"solo": 0, "batch": 0}
    routed = active.copy()
    waiting = None
    created = int(time.time())
    stream_path = "/v1/monitor/stream"
    counters = dict(requests=0, full=0, wire=0, unknown=0)
    monitor_digest = None
    if monitor_state is not None:
        import q4runtime
        from q4_sample import Feed
        from q4_collector import Collector
        digest_file = q4runtime.ROOT / "monitor.sha256"
        if digest_file.is_file() and not digest_file.is_symlink():
            monitor_digest = digest_file.read_text(encoding="ascii").strip()
            if len(monitor_digest) != 64 or any(c not in "0123456789abcdef" for c in monitor_digest):
                raise ValueError("监控凭据摘要格式错误")
        feed = Feed(Collector(solo_port, solo_key, batch_port, batch_key, monitor_state), counters)

    @web.middleware
    async def authorize(request, handler):
        if request.remote != "127.0.0.1":
            return _error(403, "仅允许本机连接", "permission_error")
        auth = request.headers.getall("Authorization", [])
        if len(auth) != 1 or not auth[0].isascii() or not auth[0].startswith("Bearer "):
            return _error(401, "请提供有效的 Bearer 密钥", "authentication_error")
        if not secrets.compare_digest(auth[0], expected):
            # 监控专用密钥只允许读取指标，不能用来调用推理或管理接口。
            if (not monitor_digest or request.method != "GET" or request.path != stream_path
                    or not secrets.compare_digest(hashlib.sha256(auth[0][7:].encode("ascii")).hexdigest(), monitor_digest)):
                return _error(401, "请提供有效的 Bearer 密钥", "authentication_error")
        if request.path == stream_path and "Origin" in request.headers:
            return _error(403, "请通过本机监控页访问", "permission_error")
        return await handler(request)

    async def list_models(request):
        data = [{"id": name, "object": "model", "created": created, "owned_by": "local"}
                for name in models]
        return web.json_response({"object": "list", "data": data})

    async def stats(request):
        return web.json_response({"active": active, "routed": routed, "waiting": int(waiting is not None)})

    async def choose(model):
        nonlocal waiting
        if model != AUTO_MODEL:
            route = "solo" if model == solo_model else "batch"
        elif waiting is not None or any(active.values()):
            route = "batch"
        else:
            # 只有空闲时的首个请求等待。第二个请求即使很快结束，也会唤醒首个。
            waiting = signal = asyncio.Event()
            deadline = time.perf_counter() + gather_ms / 1000
            try:
                # 某些事件循环的计时精度低于合并窗口，超时后复核实际时长。
                while not signal.is_set() and (remaining := deadline - time.perf_counter()) > 0:
                    try:
                        async with asyncio.timeout(remaining):
                            await signal.wait()
                    except TimeoutError:
                        continue
            finally:
                waiting = None
            route = "batch" if signal.is_set() else "solo"
        if waiting is not None:
            waiting.set()
        return route

    async def chat(request):
        try:
            raw_body = await request.read()
            body = json.loads(raw_body)
        except (ValueError, RecursionError):
            return _error(400, "请求体应为有效 JSON")
        if not isinstance(body, dict) or not isinstance(body.get("model"), str):
            return _error(400, "请指定模型名")
        if body["model"] not in models:
            return _error(404, "该模型不可用")
        route = await choose(body["model"])
        body["model"], url, key = backends[route]
        try:
            payload = json.dumps(body, ensure_ascii=False, allow_nan=False,
                                 separators=(",", ":")).encode()
        except (ValueError, RecursionError):
            return _error(400, "请求体应为有效 JSON")
        # 路由确定后到计数完成前不让出执行权，其他请求能同时看到两者。
        active[route] += 1
        routed[route] += 1
        counters["requests"] += 1
        counters["full"] += len(raw_body)
        del raw_body
        if request.content_length is None:
            counters["unknown"] += 1
        else:
            counters["wire"] += request.content_length
        try:
            return await _forward(request, url, key, payload)
        finally:
            active[route] -= 1

    app = web.Application(
        middlewares=[authorize], client_max_size=64 * 1024 * 1024,
        handler_args={"handler_cancellation": True, "access_log": None},
    )
    app.cleanup_ctx.append(_session)
    if monitor_state is not None:
        app.router.add_get(stream_path, feed.stream, allow_head=False)
        app.on_startup.append(feed.start)
        app.on_shutdown.append(feed.stop)
    app.router.add_get("/v1/models", list_models, allow_head=False)
    app.router.add_get("/stats", stats, allow_head=False)
    app.router.add_post(_CHAT_PATH, chat)
    return app
