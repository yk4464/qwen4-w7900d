"""只读取 Qwen4 官方 MTP 所需的 BF16 张量，生成与原 rt 并排的 Strata 草稿。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np


REV = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
PINS_SHA = "76fb7e6d5d4067ba390b3b51ba6dd57e871990791f79db91fb824834801ba9f9"
# 固定版本 safetensors 文件头的字节数（含长度字段）、分片总长度和文件头摘要。
HEADERS = {
    31: (22976, 3990681344, "b66cf1fc3522278c036abb0e7891ea521fb393e7220f489085c961722be990a6"),
    32: (59192, 3983571640, "aed5e95aca181e3d9b674c3b35e407802131a1d600b6c8053abf366434d77a68"),
    33: (81472, 1775812056, "721c835acbb994608958f9fef6ba853090d12232b6893021d867ab59c1b70f7c"),
}
GATE_UP = "mtp.layers.0.mlp.experts.gate_up_proj"
DOWN = "mtp.layers.0.mlp.experts.down_proj"
MIRRORS = ("https://huggingface.co", "https://hf-mirror.com")
DEFAULT_ROOT = Path("/var/tmp/qwen4-radeon-0/xtx-model")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_range(shard, start, size, mirrors):
    end = start + size - 1
    name = f"model-{shard:05d}-of-00033.safetensors"
    for attempt in range(4):
        host = mirrors[attempt % len(mirrors)]
        url = f"{host}/Qwen/Qwen4-35B-A3B/resolve/{REV}/{name}"
        try:
            req = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            with urlopen(req, timeout=35) as r:
                expected = f"bytes {start}-{end}/{HEADERS[shard][1]}"
                if r.status != 206 or r.headers.get("Content-Range") != expected:
                    raise OSError("服务器未按指定区间返回数据")
                data = r.read(size + 1)
                if len(data) != size:
                    raise OSError("区间长度不符")
                return data
        except (OSError, EOFError, HTTPException) as exc:
            # 重定向地址可能带有临时签名，错误输出只保留分片、区间和状态。
            code = getattr(exc, "code", None) or type(exc).__name__
            print("分段读取失败", host, shard, start, end, code, flush=True)
            if attempt == 3:
                raise RuntimeError(f"分片 {shard} 的 {start}..{end} 读取失败") from None
            time.sleep(1 + attempt)


def inventory(cache, pins, mirrors):
    def header(i):
        n, _, sha = HEADERS[i]
        path = cache / f"header-{i}.bin"
        raw = path.read_bytes() if path.exists() else read_range(i, 0, n, mirrors)
        if len(raw) != n or hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"分片 {i} 的文件头与官方固定版本不符")
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        return i, json.loads(raw[8:])

    result = {}
    with ThreadPoolExecutor(3) as pool:
        for shard, fields in pool.map(header, HEADERS):
            for key, field in fields.items():
                if not key.startswith("mtp."):
                    continue
                a, b = field["data_offsets"]
                shape = tuple(field["shape"])
                if field["dtype"] != "BF16" or b - a != 2 * np.prod(shape) or key in result:
                    raise ValueError(f"官方张量布局异常 {key}")
                result[key] = (shard, HEADERS[shard][0] + a, b - a, shape)
    if set(result) != set(pins):
        raise ValueError("官方文件头与 Strata 的张量清单不匹配")
    return result


def fetch(cache, key, spec, sha, mirrors):
    shard, start, size, _ = spec
    dest = cache / (key + ".bin")
    if dest.exists():
        if dest.stat().st_size != size or digest(dest) != sha:
            raise ValueError(f"缓存校验失败，请移开损坏的文件后重试 {dest}")
        return dest
    part = dest.with_suffix(".part")
    if part.is_symlink():
        raise ValueError(f"临时文件为软链接 {part}")
    with part.open("ab") as f:
        pos = f.tell()
        while pos < size:
            count = min(32 << 20, size - pos)
            f.write(read_range(shard, start + pos, count, mirrors))
            pos += count
    if pos != size or digest(part) != sha:
        part.unlink()
        raise ValueError(f"官方张量摘要不匹配，未发布 {key}")
    part.rename(dest)
    print("SHA_OK", key, size, flush=True)
    return dest


def layout(base, pins):
    if (base / "dense.bin").stat().st_size != 67713024:
        raise ValueError("原 dense.bin 长度不符合 Qwen4 GSQ Q3_K_XL 的布局")
    info = dict(line.split() for line in (base / "experts.txt").read_text().splitlines() if line.strip())
    if info != dict(format="native", gu_type="12", d_type="12", n_expert="256",
                    n_embd="2048", n_ff="512", blob_bytes="1769472"):
        raise ValueError(f"原专家格式不符合 Q4_K/Q4_K 的预期 {info}")
    if (base / "experts.bin").stat().st_size != 452984832:
        raise ValueError("原 experts.bin 长度不符")
    rows = []
    for line in (base / "dense.txt").read_text().splitlines():
        if not line.strip():
            continue
        name, kind, m, n, offset, length = line.split()
        top = name.startswith(("pre_fc_norm_", "fc_", "hyper_connection_mixer."))
        key = ("mtp." if top else "mtp.layers.0.") + name
        rows.append((key, kind, int(m), int(n), int(offset), int(length)))
    expected = {k for k in pins if ".indexer." not in k and ".experts." not in k}
    if len(rows) != len(expected) or {r[0] for r in rows} != expected:
        raise ValueError("原 dense.txt 未能一一对应官方的 26 个稠密张量")
    return sorted(rows, key=lambda r: r[4])


def as_float(bf16):
    return (bf16.astype(np.uint32) << 16).view(np.float32)


def dense(base, output, rows, tensors, files, rt):
    shutil.copyfile(base / "dense.txt", output / "dense.txt")
    delta = 0.0
    with (base / "dense.bin").open("rb") as old, (output / "dense.bin").open("xb") as out:
        for k, kind, m, n, offset, length in rows:
            shape = (n,) if kind == "f32" and m == 1 else (m, n)
            if shape != tensors[k][3] or offset != (out.tell() + 255) // 256 * 256:
                raise ValueError(f"原运行时和官方张量形状或偏移不符 {k}")
            bf = np.fromfile(files[k], dtype="<u2").reshape(shape)
            if kind == "bf16":
                raw = bf.tobytes()
            elif kind == "f32" and "norm" in k:
                # 官方 RMSNorm 存的是以零为中心的权重，Strata 直接乘运行时的系数。
                norm = as_float(bf) + np.float32(1)
                old.seek(offset)
                ref = np.frombuffer(old.read(length), dtype="<f4")
                delta = max(delta, float(np.max(np.abs(norm - ref))))
                raw = norm.tobytes()
            elif kind == "q8_0":
                raw = rt._quant_matrix(as_float(bf), "q8_0")
            else:
                raise ValueError(f"不支持的运行时精度 {kind} {k}")
            if len(raw) != length:
                raise ValueError(f"转换后字节数不符 {k}")
            out.write(bytes(offset - out.tell()))
            out.write(raw)
        if out.tell() != (base / "dense.bin").stat().st_size:
            raise ValueError("转换后 dense.bin 总长度不符")
    print("原运行时与官方 RMSNorm 最大绝对差", delta, flush=True)


def q8_experts(output, files, rt):
    gu = np.memmap(files[GATE_UP], mode="r", dtype="<u2", shape=(256, 1024, 2048))
    down = np.memmap(files[DOWN], mode="r", dtype="<u2", shape=(256, 2048, 512))
    with (output / "experts.bin").open("xb") as out:
        for i in range(256):
            # 同一专家的 gate、up 已经按行相邻，Q8_0 每 32 个数独立量化。
            out.write(rt._quant_matrix(as_float(gu[i]), "q8_0"))
            out.write(rt._quant_matrix(as_float(down[i]), "q8_0"))
        if out.tell() != 855638016:
            raise ValueError("Q8_0 专家总长度不符")
    (output / "experts.txt").write_text(
        "format native\ngu_type 8\nd_type 8\nn_expert 256\nn_embd 2048\nn_ff 512\nblob_bytes 3342336\n")


def publish(stage, target):
    names = ("dense.bin", "dense.txt", "experts.bin", "experts.txt", "draft_vocab.bin")
    sums = {name: digest(stage / name) for name in names}
    if target.is_symlink():
        raise ValueError(f"候选路径为软链接，未覆盖 {target}")
    if target.exists():
        if not target.is_dir() or any(digest(target / name) != sums[name] for name in names):
            raise ValueError(f"候选目录已存在且内容不同，未覆盖 {target}")
    else:
        stage.rename(target)
    print("READY", target, json.dumps(sums, sort_keys=True), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--src", type=Path, default=Path("xtx-src"))
    ap.add_argument("--vocab", type=Path, default=Path("draft81.bin"))
    ap.add_argument("--with-q8", action="store_true", help="额外准备官方 Q8_0 专家候选")
    ap.add_argument("--mirror-first", action="store_true", help="优先从 hf-mirror.com 读取固定版本")
    args = ap.parse_args()
    import fcntl
    os.umask(0o077)
    sys.path.insert(0, str((args.src / "terminal" / "tools").resolve(strict=True)))
    import mtp_fetch
    import qwen4_mtp_rt as rt
    pins = mtp_fetch.SHA256_QWEN4
    table = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    if mtp_fetch.QWEN4_REVISION != REV or hashlib.sha256(table).hexdigest() != PINS_SHA:
        raise ValueError("Strata 内的 Qwen4 官方版本或摘要表不匹配")
    root = args.root.resolve(strict=True)
    base = root / "rt"
    rows = layout(base, pins)
    vocab = args.vocab.read_bytes()
    ids = np.frombuffer(vocab, dtype="<i4")
    if ids.size != 81920 or ids.min() < 0 or ids.max() >= 248320 or np.unique(ids).size != ids.size:
        raise ValueError("草稿词表必须含 81920 个互异且在 0..248319 内的 int32 编号")
    cache = root / ("mtp-official-" + REV[:8])
    cache.mkdir(mode=0o700, exist_ok=True)
    if cache.is_symlink() or cache.stat().st_uid != os.getuid():
        raise ValueError(f"缓存目录的属主或类型异常 {cache}")
    mirrors = MIRRORS[::-1] if args.mirror_first else MIRRORS
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tensors = inventory(cache, pins, mirrors)
        files = {}

        def obtain(key):
            return key, fetch(cache, key, tensors[key], pins[key], mirrors)

        with ThreadPoolExecutor(4) as pool:
            files.update(pool.map(obtain, [row[0] for row in rows]))
        target = root / "rt-official-dense"
        with tempfile.TemporaryDirectory(dir=root, prefix=".mtp-dense-") as tmp:
            stage = Path(tmp) / "rt"
            stage.mkdir()
            dense(base, stage, rows, tensors, files, rt)
            (stage / "draft_vocab.bin").write_bytes(vocab)
            for name in ("experts.bin", "experts.txt"):
                shutil.copyfile(base / name, stage / name)
                if digest(base / name) != digest(stage / name):
                    raise ValueError(f"原专家文件复制校验失败 {name}")
            publish(stage, target)
        if args.with_q8:
            with ThreadPoolExecutor(2) as pool:
                files.update(pool.map(obtain, [GATE_UP, DOWN]))
            with tempfile.TemporaryDirectory(dir=root, prefix=".mtp-q8-") as tmp:
                stage = Path(tmp) / "rt"
                stage.mkdir()
                for name in ("dense.bin", "dense.txt", "draft_vocab.bin"):
                    shutil.copyfile(target / name, stage / name)
                q8_experts(stage, files, rt)
                publish(stage, root / "rt-official-q8")


if __name__ == "__main__":
    main()
