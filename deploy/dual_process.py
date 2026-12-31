"""让两个单卡后端与本机分流服务同启同停。"""
import asyncio
from contextlib import ExitStack, suppress
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time

import aiohttp
from aiohttp import web
import yaml

from fast_dispatch import AUTO_MODEL, make_app


_HOST = "127.0.0.1"
_CTX = 270336


def _guarded_command(cmd):
    # Linux 把父进程死亡信号绑定到创建子进程的线程，因此从启动器主线程同步启动。
    # 用独立解释器设置后直接 exec，保持 PID 和退出码，避免在多线程父进程里用 preexec_fn。
    guard = """\
import ctypes
import os
import signal
import sys

PR_SET_PDEATHSIG = 1
prctl = ctypes.CDLL(None, use_errno=True).prctl
prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
if prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
    code = ctypes.get_errno()
    raise OSError(code, os.strerror(code))
# 父进程可能在子进程开始执行到设置信号之间退出。
if os.getppid() != int(sys.argv[1]):
    sys.exit("启动器已退出，未启动推理服务")
os.execvp(sys.argv[2], sys.argv[2:])
"""
    return [sys.executable, "-I", "-S", "-c", guard, str(os.getpid()), *cmd]


def _private(path, data):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w",
                   encoding="utf-8") as file:
        file.write(data)


def _members(sessions):
    # 子进程用 start_new_session 启动。最后才 wait，保证清理期间会话首进程的 PID 不会复用。
    for entry in Path("/proc").glob("[0-9]*"):
        pid = int(entry.name)
        try:
            if os.getsid(pid) in sessions and (entry / "stat").read_bytes().rsplit(b") ", 1)[1][:1] != b"Z":
                yield pid
        except (FileNotFoundError, ProcessLookupError):
            continue


def _stop(children):
    if not children:
        return
    sessions = {child.pid for child in children}
    for child in reversed(children):
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 15
    while any(_members(sessions)) and time.monotonic() < deadline:
        time.sleep(.15)
    # Strata 的原生推理进程有自己的进程组，仍属于服务进程创建的会话。
    for pid in _members(sessions):
        with suppress(ProcessLookupError):
            fd = os.pidfd_open(pid)
            try:
                if os.getsid(pid) in sessions:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
            finally:
                os.close(fd)
    for child in children:
        child.wait(timeout=10)


def _environment():
    keep = {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "PYTHONPATH", "LD_LIBRARY_PATH",
            "XDG_CACHE_HOME", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES"}
    return {k: v for k, v in os.environ.items()
            if k in keep or k.startswith(("ROCM_", "ROCR_", "HIP_", "HSA_", "AMD_", "MIOPEN_"))}


async def _request(http, port, key, path, body=None):
    headers = {"Authorization": "Bearer " + key} if key else {}
    url = f"http://{_HOST}:{port}{path}"
    async with http.request("GET" if body is None else "POST", url, headers=headers,
                            json=body, allow_redirects=False, timeout=120 if body else 5) as response:
        if key is None:
            if response.status not in (401, 403):
                raise RuntimeError(f"端口 {port} 未拒绝无密钥请求，HTTP {response.status}")
            return
        if response.status != 200:
            raise RuntimeError(f"端口 {port} {path} 返回 HTTP {response.status}")
        return await response.json(content_type=None)


async def _models(http, port, key, expected):
    await _request(http, port, None, "/v1/models")
    models = await _request(http, port, key, "/v1/models")
    if [item["id"] for item in models["data"]] != expected:
        raise RuntimeError(f"端口 {port} 实际加载的模型与配置不符")


async def _ready(http, port, key, model, slots, *, ready=None, spec=None):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        try:
            if ready is not None:
                if ready.is_file():
                    break
            else:
                stats = await _request(http, port, key, "/stats")
                if stats.get("kv_tokens_max"):
                    break
        except (aiohttp.ClientConnectionError, TimeoutError):
            pass
        await asyncio.sleep(.4)
    else:
        raise TimeoutError(f"端口 {port} 等待加载模型超时")
    await _models(http, port, key, [model])
    if ready is not None:
        rows = await _request(http, port, key, "/slots")
        count = len(rows)
        ctx = pool = min((int(row["n_ctx"]) for row in rows), default=0)
    else:
        props = await _request(http, port, key, "/props")
        if (stats["model"] != model or stats["version"].lstrip("v") != "2.14.0"
                or not Path(props["model_path"]).samefile(spec["model"])):
            raise RuntimeError("Radiance 版本或模型文件与配置不符")
        count, pool = int(stats["max_num_seqs"]), int(stats["kv_tokens_max"])
        ctx = int(props["default_generation_settings"]["n_ctx"])
    if count != slots or min(ctx, pool) < _CTX:
        raise RuntimeError(f"{model} 容量不符，槽位 {count}/{slots}，上下文 {ctx}，KV {pool}")
    print(f"{model} 已就绪，槽位 {count}，上下文 {ctx}，KV {pool} tokens", flush=True)


async def _check(http, port, key, solo, batch):
    for target, model, a, b in ((AUTO_MODEL, solo, 43, 29), (batch, batch, 8, 43)):
        body = {"model": target, "messages": [{"role": "user", "content":
                f"请计算 {a} 乘以 {b}，最终答案只输出十进制整数。"}],
                "temperature": 0, "max_tokens": 2048, "stream": False}
        data = await _request(http, port, key, "/v1/chat/completions", body)
        choice = data["choices"][0]
        msg = choice["message"]
        thought = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        details = data.get("usage", {}).get("completion_tokens_details") or {}
        answer = (msg.get("content") or "").strip().replace(",", "")
        if (data.get("model") != model or choice.get("finish_reason") != "stop"
                or not (thought or int(details.get("reasoning_tokens") or 0) > 0)
                or re.findall(r"[+-]?\d+(?:\.\d+)?", answer) != [str(a * b)]):
            raise RuntimeError(f"{model} 的模型身份、思考、算术或自然结束校验失败")
        print(f"{model} 已通过前端实测，{a} × {b} = {a*b}，有思考且自然结束", flush=True)
    if (await _request(http, port, key, "/stats"))["routed"] != {"solo": 1, "batch": 1}:
        raise RuntimeError("前端分流计数不符")


async def _run(solo, batch, rad_exe, rad_home, state, front_key, front_port, check_only):
    server = batch["server"]
    (batch_model, spec), = batch["models"].items()
    solo_model = solo["model_name"]
    sport, bport = solo["port"], server["port"]
    if (solo["host"] != _HOST or server["host"] != _HOST
            or len({sport, bport, front_port}) != 3 or not 1 <= front_port <= 65535):
        raise ValueError("双引擎与前端须使用互不相同的本机端口")
    solo_key, batch_key = ("sk-" + secrets.token_urlsafe(32) for _ in range(2))
    app = make_app(front_key, solo_key, batch_key, solo_model, batch_model,
                   solo_port=sport, batch_port=bport, monitor_state=state)
    for port in (front_port, sport, bport):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((_HOST, port))

    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    cause = None
    children = []

    def abort(reason):
        nonlocal cause
        if cause is None:
            cause = reason
            task.cancel()

    def watch(pid, label):
        fd = os.pidfd_open(pid)
        stack.callback(os.close, fd)

        def exited():
            loop.remove_reader(fd)
            abort(RuntimeError(f"{label} 进程 {pid} 意外退出"))

        loop.add_reader(fd, exited)
        stack.callback(loop.remove_reader, fd)

    def spawn(name, cmd, cwd, env):
        log = state / (name + ".log")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
        with os.fdopen(os.open(log, flags, 0o600), "ab") as output:
            proc = subprocess.Popen(_guarded_command(cmd), cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(proc)
        watch(proc.pid, name)
        print(f"正在启动 {name}，进程 {proc.pid}，日志 {log}", flush=True)
        return proc

    with ExitStack() as stack:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous = signal.getsignal(sig)
            loop.add_signal_handler(sig, abort, SystemExit(128 + sig))
            stack.callback(signal.signal, sig, previous)
            stack.callback(loop.remove_signal_handler, sig)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=state, prefix="dual-")))
        stack.callback(_stop, children)
        scfg, bcfg, ready = tmp / "strata.json", tmp / "radiance.yaml", tmp / "strata.ready"
        _private(scfg, json.dumps({**solo, "api_key": solo_key}, ensure_ascii=False))
        _private(bcfg, yaml.safe_dump(batch, sort_keys=False))
        common = _environment()
        env = {**common, **solo["env"], "STRATA_KEEP_LEFTOVERS": "1", "HF_HUB_OFFLINE": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (solo["cwd"], common.get("PYTHONPATH"))))
        try:
            async with aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar()) as http:
                proc = spawn("strata-server", [sys.executable, "-u", "-m", "serve.server",
                             "--config", str(scfg), "--engine", "strata", "--host", _HOST,
                             "--port", str(sport), "--offline", "--ready-file", str(ready)],
                             solo["cwd"], env)
                await _ready(http, sport, solo_key, solo_model, solo["parallel"], ready=ready)
                if json.loads(ready.read_text(encoding="utf-8"))["pid"] != proc.pid:
                    raise RuntimeError("Strata 就绪记录与本次进程不符")
                for pid in _members({proc.pid}):
                    if Path(f"/proc/{pid}/exe").samefile(solo["exe"]):
                        watch(pid, "Strata 推理")
                        break
                else:
                    raise RuntimeError("未找到本次启动的 Strata 推理进程")
                spawn("radiance-server", [str(rad_exe), "--config", str(bcfg)], rad_exe.parent.parent,
                      {**common, "RADIANCE_HOME": str(rad_home), server["api-key-env"]: batch_key})
                await _ready(http, bport, batch_key, batch_model, spec["max-num-seqs"], spec=spec)
                runner = web.AppRunner(app, access_log=None, shutdown_timeout=2)
                await runner.setup()
                try:
                    await web.TCPSite(runner, _HOST, front_port).start()
                    await _models(http, front_port, front_key, [AUTO_MODEL, solo_model, batch_model])
                    if check_only:
                        await _check(http, front_port, front_key, solo_model, batch_model)
                    else:
                        print(f"本机接口 http://{_HOST}:{front_port}/v1\n自动分流 {AUTO_MODEL}"
                              f"\n单路模型 {solo_model}\n批量模型 {batch_model}", flush=True)
                        await asyncio.Future()
                finally:
                    await runner.cleanup()
        except asyncio.CancelledError:
            if cause is not None:
                raise cause from None
            raise


def run_pair(solo: dict, batch: dict, *, rad_exe: Path, rad_home: Path, state: Path,
             front_key: str, front_port: int = 18000, check_only: bool = False) -> None:
    """在持有启动锁的 Linux 主线程运行。自检完成后返回，服务模式持续至信号或后端退出。"""
    asyncio.run(_run(solo, batch, rad_exe.resolve(strict=True), rad_home.resolve(strict=True),
                     state.resolve(strict=True), front_key, front_port, check_only))
