"""准备单卡 Strata 的 Q3_K_XL 主模型、可选的 29 层 XXS 专家和官方稠密 MTP。

Linux Python 3.12。完整成品只需标准库与同目录下的 prepare_gsq.py、gsq_files.json。
混合专家另需 xxs_q2k_experts.txt 与同版本的 XXS 首分片。
首次转换另需 official_mtp.py、draft81.bin、固定版 Strata terminal、NumPy 和 regex。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import prepare_gsq as gsq


VOCAB = (81_920 * 4, "94e9e4790f6a5c980452ea729f00a1e1c22e5e20351a4c15bf5c283eca05c7a3")
DENSE_SHA = "df816413bbaa3459bcc4287e185dd2a0d56d5d4079bb056d0d4c164b5ee490fb"
XXS_PACK = "pack-xxs63-q2k"
XXS = ("Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf", 14_460_526_880,
       "34b840dd43e0fe8a261718571c7e0d114a201cdf2369e2bdbe492ee292d1a6fe")
XXS_TABLE = (4205, "9246f58471e0455ff3e7e2314480aa7b5e55925af1ade5cde298c9daa7d2738e")


def _missing(target):
    if target.is_symlink() or target.exists() and not target.is_dir():
        raise ValueError(f"官方 MTP 目录异常，未写入 {target}")
    files = gsq.manifest()
    specs = {name: files["rt/" + name] for name in ("dense.txt", "experts.bin", "experts.txt")}
    specs["dense.bin"] = (files["rt/dense.bin"][0], DENSE_SHA)
    specs["draft_vocab.bin"] = VOCAB
    return {name: spec for name, spec in specs.items() if not gsq.verified(target / name, *spec)}


def _check_cache(path, *, required=False, writable=False):
    if path.is_symlink() or path.exists() and (
            not path.is_file() or writable and path.stat().st_nlink != 1):
        raise ValueError(f"官方张量缓存路径异常，未写入 {path}")
    if required and not path.exists():
        raise FileNotFoundError(f"离线模式缺少官方张量缓存 {path}")


def _convert_dense(args):
    # 上游工具导入时修改 sys.path 和进程的 TLS 配置，仅在转换子进程中加载。
    import fcntl
    import official_mtp as mtp

    sys.path.insert(0, str(args.terminal / "tools"))
    import mtp_fetch
    import qwen4_mtp_rt as rt

    pins = mtp_fetch.SHA256_QWEN4
    table = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    if mtp_fetch.QWEN4_REVISION != mtp.REV or hashlib.sha256(table).hexdigest() != mtp.PINS_SHA:
        raise ValueError("Strata 内的 Qwen4 官方版本或摘要表不匹配")
    base = args.root / "rt"
    rows = mtp.layout(base, pins)
    keys = [row[0] for row in rows]
    cache = args.root / ("mtp-official-" + mtp.REV[:8])
    gsq.directory(cache)
    if cache.stat().st_uid != os.getuid():
        raise ValueError(f"官方张量缓存目录属主异常 {cache}")
    _check_cache(cache / ".lock", writable=True)
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for shard in mtp.HEADERS:
            _check_cache(cache / f"header-{shard}.bin", required=args.offline)
        for key in keys:
            _check_cache(cache / (key + ".bin"), required=args.offline)
            _check_cache(cache / (key + ".part"), writable=True)
        mirrors = mtp.MIRRORS[::-1] if args.mirror_first else mtp.MIRRORS
        if args.offline:
            mirrors = ()
        tensors = mtp.inventory(cache, pins, mirrors)

        def obtain(key):
            return key, mtp.fetch(cache, key, tensors[key], pins[key], mirrors)

        with ThreadPoolExecutor(max_workers=min(args.workers, 4)) as pool:
            files = dict(pool.map(obtain, keys))
        mtp.dense(base, args.stage, rows, tensors, files, rt)


def _install(root, terminal, vocab, missing, *, offline, mirror_first, workers):
    target = root / "rt-official-dense"
    needed = sum(spec[0] for spec in missing.values())
    if shutil.disk_usage(root).free < needed:
        raise OSError(f"缺少生成官方 MTP 所需的 {needed} 字节临时空间")
    with tempfile.TemporaryDirectory(dir=root, prefix=".solo-mtp-") as tmp:
        stage = Path(tmp)
        if "dense.bin" in missing:
            cmd = [sys.executable, "-B", "-u", Path(__file__).absolute(), root,
                   terminal, stage, "--workers", str(workers)]
            if offline:
                cmd.append("--offline")
            if mirror_first:
                cmd.append("--mirror-first")
            subprocess.run(cmd, check=True)
        for name, spec in missing.items():
            # dense() 同时写出 dense.bin 和 dense.txt。其余缺件可从已校验的本地原件补齐。
            if name not in ("dense.bin", "dense.txt") or "dense.bin" not in missing:
                source = vocab if name == "draft_vocab.bin" else root / "rt" / name
                shutil.copyfile(source, stage / name)
            if not gsq.verified(stage / name, *spec):
                raise FileNotFoundError(f"转换工具未生成 {name}")
        gsq.directory(target)
        for name in missing:
            os.link(stage / name, target / name)


def _xxs_pack(root, pack, *, create=False):
    # 共享已校验的 XL 文件。只允许指向同级 pack 的相对链接，不能另带覆盖原生表的专家文件。
    if pack.is_symlink() or not pack.is_dir() or (pack / "tokenizer").is_symlink():
        raise ValueError(f"混合专家目录异常 {pack}")
    for name in ("experts.bin", "experts.bin.map", "hadamard.txt"):
        if os.path.lexists(pack / name):
            raise ValueError(f"混合专家目录中存在额外权重 {pack / name}")
    for name in gsq.manifest():
        if not name.startswith("pack/") or name == "pack/native_experts.txt":
            continue
        link = pack / Path(name).relative_to("pack")
        relative = Path(os.path.relpath(root / name, link.parent))
        if create:
            link.parent.mkdir(exist_ok=True)
            link.symlink_to(relative)
        if not link.is_symlink() or link.readlink() != relative or not link.samefile(root / name):
            raise ValueError(f"混合专家引用与已校验的主模型不符 {link}")
    table = pack / "native_experts.txt"
    if create:
        shutil.copyfile(Path(__file__).with_name("xxs_q2k_experts.txt"), table)
    if not gsq.verified(table, *XXS_TABLE):
        raise FileNotFoundError(f"混合专家表缺失 {table}")


def _prepare_xxs(root, **options):
    import fcntl

    if (gsq.REPO != "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF" or
            gsq.REV != "5b8788d17dd22efd7ba0b78c05ac2d02ce35a121"):
        raise ValueError("混合专家表与下载器的仓库版本不符")
    target = root / XXS_PACK
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = os.path.lexists(target)
        if ready:
            _xxs_pack(root, target)
        elif not gsq.verified(Path(__file__).with_name("xxs_q2k_experts.txt"), *XXS_TABLE):
            raise FileNotFoundError("启动包缺少混合专家表 xxs_q2k_experts.txt")
        # fetch 校验现存整片或按已落盘的分段核算本分区剩余空间，不复制权重。
        gsq.fetch(root, XXS, **options)
        if not ready:
            with tempfile.TemporaryDirectory(dir=root, prefix=".solo-xxs-") as tmp:
                stage = Path(tmp)
                _xxs_pack(root, stage, create=True)
                if os.path.lexists(target):
                    raise FileExistsError(f"混合专家目录已存在，未覆盖 {target}")
                stage.rename(target)
    finally:
        os.close(fd)


def prepare_solo(root, terminal, vocab, *, offline=False, mirror_first=True, workers=12,
                 expert_pack="pack") -> Path:
    """返回模型根目录的绝对路径。启动参数 --mtp 使用其下的 rt-official-dense。"""
    root, terminal, vocab = (Path(p).absolute() for p in (root, terminal, vocab))
    if expert_pack not in ("pack", XXS_PACK):
        raise ValueError(f"未知的专家目录 {expert_pack!r}")
    if root.is_symlink():
        raise ValueError(f"模型目录是软链接 {root}")
    missing = _missing(root / "rt-official-dense")
    if "draft_vocab.bin" in missing and not gsq.verified(vocab, *VOCAB):
        raise FileNotFoundError(f"缺少 81920 词草稿词表 {vocab}")
    options = dict(offline=offline, mirror_first=mirror_first, workers=workers)
    root = gsq.prepare(root, terminal, **options)
    if missing:
        _install(root, terminal, vocab, missing, **options)
    if expert_pack == XXS_PACK:
        _prepare_xxs(root, **options)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从官方 BF16 张量转换单卡 MTP 的稠密部分")
    parser.add_argument("root", type=Path)
    parser.add_argument("terminal", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--mirror-first", action="store_true")
    os.umask(0o077)
    _convert_dense(parser.parse_args())
