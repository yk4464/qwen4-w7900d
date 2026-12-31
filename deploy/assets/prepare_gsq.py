"""准备 Strata 的 Qwen4 GSQ-RCO Q3_K_XL 主模型、Q8 词表和原生 MTP。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from urllib.request import Request, urlopen


REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
REV = "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121"
MAIN = ("Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf", 18_772_705_568,
        "4e2eb154f46317735a9d6ab93e6dc20526b648d2e3840ce6e8e543e8dbd735ad")
NGRAM = ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21_760_487_616,
         "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")
MANIFEST_SHA = "fcec7d9343846b9316516ee1d1f895180843f3422d9832568ebb5d8083c3b2ff"
HOSTS = ("https://huggingface.co", "https://hf-mirror.com")
STEP = 8 << 20


def manifest():
    files = json.loads(Path(__file__).with_name("gsq_files.json").read_bytes())
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != MANIFEST_SHA:
        raise ValueError("gsq_files.json 与固定版本不符")
    # 该转换记录含安装目录的绝对路径，推理时不读取它。
    del files["pack/compat-bf16.json"]
    return files


def directory(path):
    if path.is_symlink():
        raise ValueError(f"目录是软链接，未写入 {path}")
    path.mkdir(mode=0o700, exist_ok=True)


def verified(path, size, digest):
    if path.is_symlink():
        raise ValueError(f"文件是软链接，未使用 {path}")
    if not path.exists():
        return False
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"文件类型或长度不符，未覆盖 {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 不匹配，未覆盖 {path}")
    print("SHA_OK", path, flush=True)
    return True


def read_chunk(name, size, start, end, hosts, stop):
    for attempt in range(8):
        if stop.is_set():
            raise InterruptedError("下载已中止")
        host = hosts[attempt % len(hosts)]
        req = Request(f"{host}/{REPO}/resolve/{REV}/{name}", headers={
            "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        try:
            with urlopen(req, timeout=45) as r:
                if r.status != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise OSError("响应分段不匹配")
                data = r.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise OSError("响应长度不匹配")
                return data
        except (OSError, EOFError, HTTPException) as exc:
            # 重定向链接可能带临时签名，错误只输出状态码或异常类型。
            code = getattr(exc, "code", type(exc).__name__)
            print("分段读取失败", host, start, end, code, flush=True)
            if attempt == 7:
                raise RuntimeError(f"{name} 分段失败，重新运行可续传") from None
            delay = min(30, 2 ** attempt)
            if code == 429:
                retry = exc.headers.get("Retry-After", "")
                delay = max(30, int(retry) if retry.isdigit() else 30)
            stop.wait(delay)


def fetch(root, info, *, offline, mirror_first, workers):
    name, size, digest = info
    path = root / name
    if verified(path, size, digest):
        return path
    if offline:
        raise FileNotFoundError(f"离线模式缺少 {path}")
    part = path.with_name(f".{path.name}.{digest[:16]}.part")
    index = part.with_suffix(".chunks")
    for p in (part, index):
        if p.is_symlink() or p.exists() and (not p.is_file() or p.stat().st_nlink != 1):
            raise ValueError(f"暂存路径异常，未写入 {p}")
    if not part.exists():
        if index.exists() and index.stat().st_size:
            raise ValueError(f"缺少分段索引对应的暂存文件，请先移走 {index}")
        with part.open("xb") as f:
            f.truncate(size)
    if part.stat().st_size != size:
        raise ValueError(f"暂存文件大小不匹配，请先移走 {part} 和对应的索引")
    count = (size + STEP - 1) // STEP
    done = set()
    if index.exists():
        # 中断时索引可能只写了一半。逐片重算摘要，未落盘的分段会重新下载。
        with part.open("rb") as f:
            for line in index.read_bytes().splitlines():
                fields = line.split()
                if len(fields) != 2 or not fields[0].isdigit() or len(fields[0]) > 10:
                    continue
                i = int(fields[0])
                if i < count:
                    f.seek(i * STEP)
                    if hashlib.sha256(f.read(STEP)).hexdigest().encode() == fields[1]:
                        done.add(i)
    remaining = size - sum(min(STEP, size - i * STEP) for i in done)
    allocated = getattr(part.stat(), "st_blocks", 0) * 512
    if shutil.disk_usage(root).free < min(remaining, size - allocated):
        raise OSError(f"下载空间不足，已保留可续传分段 {part}")
    print("下载", name, "已核对分段", len(done), "/", count, flush=True)
    hosts = HOSTS[::-1] if mirror_first else HOSTS
    stop = threading.Event()

    def transfer(i):
        start = i * STEP
        data = read_chunk(name, size, start, min(start + STEP, size) - 1, hosts, stop)
        with part.open("r+b") as f:
            f.seek(start)
            f.write(data)
        return i, hashlib.sha256(data).hexdigest()

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        with index.open("ab") as journal:
            journal.write(b"\n")
            jobs = [pool.submit(transfer, i) for i in range(count) if i not in done]
            for job in as_completed(jobs):
                i, sha = job.result()
                journal.write(f"{i} {sha}\n".encode())
                journal.flush()
                done.add(i)
                if len(done) % 64 == 0 or len(done) == count:
                    print(name, len(done), "/", count, flush=True)
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
    try:
        if not verified(part, size, digest):
            raise FileNotFoundError(part)
    except ValueError:
        # 服务端若返回了等长的错误数据，局部分段摘要也会与它相符。
        index.unlink()
        raise
    os.link(part, path)
    index.unlink()
    part.unlink()
    return path


def build(root, terminal, files, missing, main):
    tools = terminal / "tools"
    trunk = root / "trunk40.gguf"
    commands = {
        "trunk40.gguf": ("qwen4_split_gguf.py", "--gguf", main, "--out"),
        "pack": ("iq_pack.py", "--gguf", trunk, "--compat-bf16", "--out"),
        "rt": ("qwen4_mtp_rt.py", "--gguf", main, "--experts", "native", "--out"),
        "profile.bin": ("qwen4_neutral_profile.py",),
    }
    for group, (script, *args) in commands.items():
        members = [name for name in files if name.split("/")[0] == group]
        if missing.isdisjoint(members):
            continue
        needed = sum(files[name][0] for name in members)
        if shutil.disk_usage(root).free < needed:
            raise OSError(f"缺少生成 {group} 所需的 {needed} 字节临时空间")
        with tempfile.TemporaryDirectory(dir=root, prefix=".gsq-build-") as tmp:
            stage = Path(tmp)
            subprocess.run([sys.executable, "-B", "-u", tools / script, *args, stage / group],
                           cwd=terminal, check=True)
            for name in members:
                if not verified(stage / name, *files[name]):
                    raise FileNotFoundError(f"转换工具未生成 {name}")
            # 优先整体发布。已有部分文件时只补齐缺项，硬链接不会替换已有文件。
            if (stage / group).is_file():
                os.link(stage / group, root / group)
            elif not (root / group).exists():
                (stage / group).rename(root / group)
            else:
                for name in members:
                    if name in missing:
                        directory((root / name).parent)
                        os.link(stage / name, root / name)


def prepare(root: Path, terminal: Path, *, offline=False, mirror_first=False, workers=12) -> Path:
    """校验并补齐运行文件。已有完整成品时不需要原始主分片和网络。"""
    import fcntl

    if not 1 <= workers <= 32:
        raise ValueError("下载线程数应在 1 到 32 之间")
    root = Path(root).absolute()
    terminal = Path(terminal).absolute()
    if root.is_symlink():
        raise ValueError(f"模型目录是软链接 {root}")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = manifest()
        for rel in ("pack", "pack/tokenizer", "rt", "ngram"):
            p = root / rel
            if p.is_symlink() or p.exists() and not p.is_dir():
                raise ValueError(f"模型子目录异常 {p}")
        # Strata 会优先加载这个可选文件，导致实际权重偏离已校验的原生 GGUF。
        extra = root / "pack/experts.bin"
        if extra.exists() or extra.is_symlink():
            raise ValueError(f"存在额外的专家权重，未覆盖 {extra}")
        for leftover in root.glob(".gsq-build-*"):
            print("忽略先前中断保留的转换目录，可在确认后移走", leftover, flush=True)
        missing = {name for name, spec in files.items() if not verified(root / name, *spec)}
        if missing - {"profile.bin"}:
            required = ["numpy"]
            if "trunk40.gguf" in missing:
                required.append("qwen4_split_gguf")
            if any(name.startswith("rt/") for name in missing):
                required.append("qwen4_mtp_rt")
            if any(name.startswith("pack/") for name in missing):
                required += ["iq_pack", "strata_tokenizer", "exit_with_parent"]
            subprocess.run([sys.executable, "-B", "-c", "import " + ", ".join(required)],
                           cwd=terminal / "tools", check=True)
        options = dict(offline=offline, mirror_first=mirror_first, workers=workers)
        main = None
        if "trunk40.gguf" in missing or any(name.startswith("rt/") for name in missing):
            main = fetch(root, MAIN, **options)
        directory(root / "ngram")
        fetch(root, NGRAM, **options)
        build(root, terminal, files, missing, main)
        return root
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path, help="模型目录")
    ap.add_argument("--terminal", required=True, type=Path, help="包含 tools 的 Strata terminal 目录")
    ap.add_argument("--offline", action="store_true", help="仅校验或从已有分片生成，不联网")
    ap.add_argument("--mirror-first", action="store_true", help="优先使用 hf-mirror.com")
    ap.add_argument("--workers", type=int, default=12, help="并发下载线程数，默认 12")
    os.umask(0o077)
    root = prepare(**vars(ap.parse_args()))
    print("GSQ 准备完成", root, flush=True)


if __name__ == "__main__":
    main()
