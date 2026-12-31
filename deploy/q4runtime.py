"""Radeon Cloud 的 Qwen4-35B-A3B-Uncensored 启动器。"""
from __future__ import annotations
import argparse
import hashlib
import io
import signal
import json
import os
import re
import secrets
import shutil
import socket
import subprocess as sp
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from http.client import IncompleteRead

MODEL = "Qwen4-35B-A3B-Uncensored"
PORT = 8000
BASE = f"http://127.0.0.1:{PORT}"
MAIN = ("OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        "81a0b3d826fcfb27cdc3a04ee91df94218a451d7", MODEL+"-Q4_K_M.gguf", 36007915296,
        "15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05")
DRAFT = ("RadixArk/Qwen4-35B-A3B-Dflash2","162f0a55c9d0649a91eaf7d4514df15f6c5c95c8","model.safetensors",790326352,"50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d")
RAD = ("davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2","ff20563d96af7769ee51483c950d046cd7de5401","qwen4-35b-a3b-uncensored-iq4r-v4-df2.rad",42790420480,"7f14daffec93b70b87ea8799400ec92ddfc0253b06837bd73f38fc2d439ead04")
CTX = 393216
STRATA_CTX = 327680
MODEL_SLOTS = 3
PRIVATE = 18001
SCRATCH = Path("/var/tmp") / f"qwen4-radeon-{os.getuid() if hasattr(os, 'getuid') else 0}"
STATE = SCRATCH / "run"
WORKSPACE = Path("/workspace")
SHARED = WORKSPACE / "qwen4-radeon"

def storage_root():
    # 部分云盘会把 root 映射为匿名用户。只有空工作区才自动改用实例私有盘。
    if (hasattr(os,"getuid") and os.getuid()==0 and WORKSPACE.is_dir()
            and WORKSPACE.stat().st_uid==65534 and not SHARED.is_symlink()
            and (not SHARED.exists() or (SHARED.is_dir() and SHARED.stat().st_uid==65534
                                         and not any(SHARED.iterdir())))):
        return SCRATCH / "model"
    return SHARED

ROOT = storage_root()
KEY = ROOT / "api.key"

def say(*v):
    print(*v,flush=True)

def verify(path,sha):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise RuntimeError(f"SHA-256 不匹配，未载入 {path}")

def fetch_weights(info,folder):
    repo,rev,name,size,sha=info
    target=folder/name
    if target.is_symlink(): raise RuntimeError(f"权重路径为软链接，请核对 {target}")
    if target.is_file():
        say("校验",name)
        verify(target,sha)
        return target
    say("下载",name)
    part=folder/(name+".part8")
    index=folder/(name+".ranges8")
    step=8*1024**2
    count=(size+step-1)//step
    for p in (part,index):
        if p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink!=1)):
            raise RuntimeError(f"下载暂存路径异常，未写入 {p}")
    if part.exists():
        if not index.is_file() or part.stat().st_size!=size:
            raise RuntimeError(f"下载暂存文件与索引不匹配，未覆盖 {part}")
        done={int(i) for i in index.read_text().splitlines() if i.isdigit() and int(i)<count}
        say('已校验分片索引，继续下载',len(done),'/',count)
    else:
        if index.exists() and index.stat().st_size:raise RuntimeError(f"已有下载索引缺少对应文件，未覆盖 {index}")
        index.touch()
        with part.open("xb") as f: f.truncate(size)
        done=set()
    mutex=threading.Lock()
    stop=threading.Event()
    pause_until=[0.0]
    def get_range(i):
        start=i*step
        end=min(size,start+step)-1
        for trial in range(8):
            while pause_until[0]>time.monotonic():
                if stop.wait(max(0,pause_until[0]-time.monotonic())):return
            if stop.is_set():return
            host="huggingface.co" if trial in (4,6) else "hf-mirror.com"
            url=f"https://{host}/{repo}/resolve/{rev}/{name}"
            req=Request(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
            try:
                with urlopen(req,timeout=45) as r,part.open('r+b') as f:
                    if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
                        raise ValueError("远端返回的文件区间不符")
                    left=end-start+1
                    f.seek(start)
                    while left:
                        data=r.read(min(left,1024**2))
                        if not data:raise EOFError("分段下载中断")
                        f.write(data)
                        left-=len(data)
                with mutex:
                    with index.open('a') as cache: print(i,file=cache)
                    done.add(i)
                    if len(done)%64==0 or len(done)==count: say(name,len(done),"/",count)
                return
            except (OSError,ValueError,EOFError,IncompleteRead) as exc:
                say(f"{host} 分段 {i} 第 {trial+1} 次失败",type(exc).__name__)
                if getattr(exc,'code',0)==429:
                    wait=exc.headers.get('Retry-After','30')
                    with mutex:
                        pause_until[0]=max(pause_until[0],time.monotonic()+max(30,int(wait) if wait.isdigit() else 30))
                if trial==7:
                    stop.set()
                    raise RuntimeError(f"{name} 下载中断。网络恢复后重新运行即可续传。") from exc
                stop.wait(min(30,2**trial))
    todo=[i for i in range(count) if i not in done]
    with ThreadPoolExecutor(20 if size>2**30 else 10) as pool:
        list(pool.map(get_range,todo))
    try: verify(part,sha)
    except RuntimeError:
        index.write_text("")
        raise
    os.link(part,target)
    part.unlink()
    index.unlink()
    return target

def init():
    if sys.version_info[:2] != (3,12):
        raise RuntimeError("请使用 Radeon Cloud Base 镜像的 Python 3.12")
    if not sys.platform.startswith("linux") or not Path('/workspace').is_dir():
        raise RuntimeError("请在 AMD Radeon Cloud 的 Notebook 内运行")
    import fcntl
    os.umask(0o077)
    if ROOT!=SHARED:
        say("工作区把 root 映射成匿名用户，权重和密钥使用实例私有目录。销毁实例后需恢复。",ROOT)
    for folder in (SCRATCH, ROOT, STATE):
        folder.mkdir(mode=0o700,exist_ok=True)
        if folder.is_symlink() or folder.stat().st_uid!=os.getuid():
            raise RuntimeError(f"目录的所有者不匹配或为软链接 {folder}")
        folder.chmod(0o700)
    lock=(ROOT/'.qwen4-launch.lock').open('a')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("另一个启动任务正在运行")
    return lock

def expose():
    local_cli=Path.home()/'.local/bin/rc-tunnel'
    cli=shutil.which('rc-tunnel') or (str(local_cli) if local_cli.is_file() else None)
    if not cli:
        installer=Path('/var/run/secrets/frp-self-service/install')
        if not installer.is_file():raise RuntimeError("实例中未提供 Radeon Cloud 官方隧道")
        sp.run([str(installer)],check=True)
        cli=str(Path.home()/'.local/bin/rc-tunnel')
    r=sp.run([cli,'status'],capture_output=True,text=True,timeout=30)
    status=r.stdout+r.stderr
    if re.search(r'Status:\s+active',status):
        if not re.search(r'Local port:\s+8000\b',status):
            raise RuntimeError("此实例已有其他端口的隧道，已保留")
    else:
        if 'Local FRPC is running' in status:
            raise RuntimeError("旧隧道已失效。确认旧隧道供这个服务使用后，运行 rc-tunnel stop 再重新启动此包。")
        if 'no active tunnel' not in status:
            raise RuntimeError("未能确认隧道状态，请运行 rc-tunnel status 检查")
        sp.run([cli,'expose','--port',str(PORT)],check=True,timeout=120)
        for _ in range(20):
            time.sleep(2)
            r=sp.run([cli,'status'],capture_output=True,text=True,timeout=25)
            status=r.stdout+r.stderr
            if re.search(r'Status:\s+active',status):break
        else:raise RuntimeError("隧道未就绪，请查看 rc-tunnel status")
    url=re.search(r'https://[A-Za-z0-9.-]+\.radeon\.firstdg\.ai\b',status)
    if not url:raise RuntimeError("未找到外部地址，请检查 rc-tunnel status")
    say("Base URL",url.group(0)+"/v1")

def unpack(spec):
    name,n,sha=spec
    dest=SCRATCH/("runtime-"+sha[:16])
    def check():
        if dest.is_symlink() or not dest.is_dir():raise RuntimeError(f"运行目录异常 {dest}")
        with zipfile.ZipFile(sys.argv[0]) as z:blob=z.read(name)
        if len(blob)!=n or hashlib.sha256(blob).hexdigest()!=sha:raise RuntimeError("引擎归档损坏 "+name)
        with tarfile.open(fileobj=io.BytesIO(blob),mode="r:xz") as t:
            for entry in t:
                p=dest/entry.name
                if not entry.isfile() or not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(dest.resolve()):
                    raise RuntimeError(f"引擎文件不完整 {p}")
                with t.extractfile(entry) as s,p.open('rb') as f:
                    if hashlib.file_digest(s,'sha256').digest()!=hashlib.file_digest(f,'sha256').digest():
                        raise RuntimeError(f"引擎校验失败 {p}")
        return dest
    if not dest.exists():
        with zipfile.ZipFile(sys.argv[0]) as z:blob=z.read(name)
        if len(blob)!=n or hashlib.sha256(blob).hexdigest()!=sha:raise RuntimeError("引擎归档损坏 "+name)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            tree=Path(td)/"files"
            tree.mkdir()
            with tarfile.open(fileobj=io.BytesIO(blob),mode="r:xz") as a:
                if not all(m.isfile() for m in a.getmembers()):raise RuntimeError("包内包含异常文件")
                a.extractall(tree,filter="data")
            tree.rename(dest)
    return check()

def get_file(info,previous=(),*,prefer_scratch=False):
    file=info[2]
    for folder in (ROOT,SCRATCH,*previous):
        if (folder/file).is_file():
            return fetch_weights(info,folder)
    for folder in (ROOT,SCRATCH):
        part=folder/(file+".part8")
        if part.is_file() and part.stat().st_size==info[3]:
            return fetch_weights(info,folder)
    # 保持已下载分段的位置，只对全新下载选择存储盘。
    for folder in ((SCRATCH,ROOT) if prefer_scratch else (ROOT,SCRATCH)):
        if shutil.disk_usage(folder).free>=info[3]+(4 if prefer_scratch else 3)*1024**3:
            if folder==SCRATCH and not prefer_scratch:say("工作区空间有限，将使用实例临时盘，销毁后需重新下载。")
            return fetch_weights(info,folder)
    raise RuntimeError("工作区和临时盘均无足够空间存放 "+file)

def verify_platform(start=True):
    probe="""import torch,json
if not torch.version.hip or not torch.cuda.is_available():raise RuntimeError("未检测到 ROCm")
d=torch.cuda.get_device_properties(0)
print(json.dumps([torch.version.hip,d.gcnArchName.split(':')[0],round(d.total_memory/2**30,1),round(torch.cuda.mem_get_info(0)[0]/2**30,1)]))
"""
    res=sp.check_output([sys.executable,'-c',probe],timeout=60,text=True)
    hip,gfx,total,free=json.loads(res.strip().splitlines()[-1])
    say("GPU",gfx,"ROCm",hip,"总显存",total,"空闲",free,"GiB")
    if gfx!="gfx1100" or total<46 or not hip.startswith("7.2."):
        raise RuntimeError("请使用 AMD W7900D 48GB 的 Radeon Cloud ROCm 7.2.x Base 镜像")
    if start and free<43:raise RuntimeError("空闲显存不足 43 GiB，未停止其他程序")

def api(path,port=PORT,body=None,auth=True,timeout=10):
    headers={"Content-Type":"application/json"}
    if auth:headers["Authorization"]="Bearer "+KEY.read_text().strip()
    data=json.dumps(body,ensure_ascii=False).encode() if body is not None else None
    req=Request(f'http://127.0.0.1:{port}'+path,headers=headers,data=data)
    with urlopen(req,timeout=timeout) as r:return json.load(r)

def check(port):
    try:api('/v1/models',port,auth=False)
    except HTTPError as e:
        if e.code!=401:raise
    else:raise RuntimeError("鉴权未生效，已阻止建立外网隧道")
    models=api('/v1/models',port)['data']
    if not any(m['id']==MODEL for m in models):raise RuntimeError("服务的模型名不一致")

def live(port):
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(('127.0.0.1',port))==0

def keyfile(allow_create):
    if KEY.is_symlink():raise RuntimeError("密钥路径为软链接")
    if not KEY.is_file():
        if not allow_create:raise RuntimeError("已有服务在运行但未找到对应的 api.key")
        with KEY.open("x") as f:print("sk-"+secrets.token_urlsafe(32),file=f)
    if not re.fullmatch(r'sk-[A-Za-z0-9_-]{32,}',KEY.read_text().strip()):
        raise RuntimeError("已有 api.key 格式异常，未覆盖文件")
    KEY.chmod(0o600)

def launch(cmd,env,cwd,log):
    with log.open("wb") as f:
        return sp.Popen(cmd,cwd=cwd,env=env,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True)

def ready(proc,port,log,timeout):
    for _ in range(timeout*4):
        if proc.poll() is not None:raise RuntimeError(f"启动失败，请查阅 {log}")
        try:
            if api('/v1/models',port,timeout=2).get("data"):
                check(port)
                return
        except (OSError,URLError,ValueError):pass
        time.sleep(.25)
    raise TimeoutError(f"等待推理服务超时，请查阅 {log}")

def stop_created(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:proc.wait(45)
        except sp.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(15)
