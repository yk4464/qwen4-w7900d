"""只跟踪当前下游连接的写入进度，不对模型预填充或解码总时长设限。"""
import asyncio
import socket
from contextlib import asynccontextmanager

_WRITE_TIMEOUT = 8.0


@asynccontextmanager
async def guard_downstream(request):
    transport = request.transport
    if transport is None or transport.is_closing():
        raise ConnectionResetError("下游已断开")
    # 公网隧道的本机接收端可能保持半开，限制积压并让零窗口超时。
    sock = transport.get_extra_info("socket")
    if sock is not None:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)
        if hasattr(socket, "TCP_USER_TIMEOUT"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, int(_WRITE_TIMEOUT * 1000))
    transport.set_write_buffer_limits(high=16384, low=4096)
    owner = asyncio.current_task()

    async def watch():
        loop = asyncio.get_running_loop()
        pending = 0
        changed = loop.time()
        while True:
            await asyncio.sleep(.5)
            if request.transport is not transport or transport.is_closing():
                owner.cancel("下游已断开")
                return
            size = transport.get_write_buffer_size()
            if not size or size < pending or not pending:
                changed = loop.time()
            elif loop.time() - changed >= _WRITE_TIMEOUT:
                print("网关：下游积压未消退，关闭对应转发流", flush=True)
                transport.abort()
                owner.cancel("下游写入阻塞")
                return
            pending = size

    watcher = asyncio.create_task(watch())
    try:
        yield
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


async def send(request, write):
    # 每次写入单独计时。读入长上下文时没有下游写入，不触发此超时。
    try:
        async with asyncio.timeout(_WRITE_TIMEOUT):
            return await write
    except TimeoutError:
        print("网关：下游写入超时，终止本次转发", flush=True)
        if request.transport is not None:
            request.transport.abort()
        raise
