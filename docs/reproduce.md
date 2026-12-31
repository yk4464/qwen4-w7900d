# 复现参考

这份指南说明如何从上游 `Strata` 基线编译改造后的单路引擎、准备 `Qwen4-35B-A3B` 权重，并按实测参数启动服务。默认推荐只复现单路 400 TPS 服务；文末附上单卡双引擎共驻与 Auto 分流的参考说明。

## 环境要求

- **显卡**：AMD Radeon PRO W7900D 48 GB，架构 `gfx1100`
- **系统与工具**：Linux、ROCm 7.2.4、`/opt/rocm/llvm/bin/clang++`、Ninja、CMake、Python 3.12
- **内存与磁盘**：建议 64 GB 以上主机内存，用于把 21.76 GB 的 `ngram-Q8_0` 表放在主存；准备权重另需预留约 50 GB 磁盘空间

## 第一步：编译改造版 Strata

1. 获取上游 `Niko1221/Strata` 并切到基线提交 `4ef9469f4ab91a17031384e028f1b3cfb4055595`。
2. 在上游仓库根目录应用本仓库的统一补丁：

```bash
git apply /path/to/qwen4-w7900d/patches/strata-w7900d.patch
```

3. 配置并编译 `strata` 可执行文件：

```bash
cmake -S engine -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_WINDOW_MAX_T=64 \
  -DSTRATA_BUILD_TESTS=OFF

cmake --build build -j 7 --target strata
```

补丁改动集中在 `engine/` 下的 44 个源码与头文件，不新增文件。

## 第二步：准备模型与草稿权重

单路使用 Hugging Face 仓库 `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`，固定版本 `5b8788d17dd22efd7ba0b78c05ac2d02ce35a121`：

- 主权重：`Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf`，约 18.77 GB
- 词表文件：`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`，约 21.76 GB
- 草稿词表：本仓库已附带 [deploy/assets/draft81.bin](../deploy/assets/draft81.bin)，对应 81,920 词草稿词表

可直接参考 [deploy/assets/prepare_gsq.py](../deploy/assets/prepare_gsq.py)、[deploy/assets/solo_assets.py](../deploy/assets/solo_assets.py)、[deploy/assets/official_mtp.py](../deploy/assets/official_mtp.py) 和 [deploy/assets/gsq_files.json](../deploy/assets/gsq_files.json) 完成下载、校验和官方稠密 MTP 草稿转换。首次转换需要上游 `Strata` 自带的 `terminal/` 目录以及 `NumPy` 和 `regex` 依赖。

## 第三步：启动单路 400 TPS 服务

完整开关清单以 [deploy/bundle.json](../deploy/bundle.json) 和 [deploy/__main__.py](../deploy/__main__.py) 为准。启动 `strata` 前需设置以下环境变量：

```bash
export STRATA_XTX_Q4=1
export STRATA_W7900D_Q4=1
export STRATA_GDN_SPLIT=2
export STRATA_NO_ARENA_THP=1
export STRATA_MS_SLOTS_ON_CACHE=0
export STRATA_BATCH_MTP=0
export STRATA_BATCH_WINDOW_PLANNER=1
export STRATA_BATCH_WINDOW_CAP=1
export STRATA_PARALLEL_STICKY_S=0
export STRATA_IO_THREADS=16
export STRATA_KEEP_LEFTOVERS=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1

export STRATA_EMBED_VRAM=0
export STRATA_HIP_EARLY=1
export STRATA_HIP_LEVELS=1
export STRATA_MTP_2TIER_VOCAB=1
export STRATA_MTP_HIP_PRIO=1
export STRATA_MTP_SLIM=1
export STRATA_PF_ALIAS=1
export STRATA_PREFILL_RING=32
export STRATA_Q4_RAW_HOST=1
export STRATA_Q6_PACKED=1
export STRATA_Q6_RAW_HOST=1
export STRATA_Q8_INPLACE=0
export STRATA_Q8_PACKED=0
export STRATA_ROPE_TABLE_SKIP=1
export STRATA_SELECT_LONG=1
export STRATA_SPEC_COST=1
export STRATA_SPEC_FIXED=1
export STRATA_SPEC_FIXED_TABLE="6.056,6.249,6.929,7.836,8.508,9.362,10.365,15.773"
export STRATA_VERIFY_EARLY_PLE_FLAG=1
export STRATA_XTX_ATTN_ALL_SHORT=1
export STRATA_XTX_DRAFT_PREFIX=1
export STRATA_XTX_DRAFT_SIGN59=1
export STRATA_XTX_FIXED_K63=6
export STRATA_XTX_FIXED_K63_PLAN="5555555556577757885888677756766666655555"
export STRATA_XTX_FIXED_K63_REF=8
export STRATA_XTX_HC_TWO62=1
export STRATA_XTX_HEAD_REFINE=1
export STRATA_XTX_HEAD_REFINE_FAST=4
export STRATA_XTX_HEAD_ROW=1
export STRATA_XTX_HEAD_SUBSPACE=1
export STRATA_XTX_MTP_GU_ORDER63=1
export STRATA_XTX_MTP_Q462=all
export STRATA_XTX_MTP_SINGLE62=1
export STRATA_XTX_OUT_MEET=1
export STRATA_XTX_PF16_61=1
export STRATA_XTX_PF_GDN62=1
export STRATA_XTX_PF_HC62=1
export STRATA_XTX_PF_SHARED62=1
export STRATA_XTX_PLE_EARLY2=1
export STRATA_XTX_PROMPT_SKIP=1
export STRATA_XTX_Q3_DOWN_DPP61=1
export STRATA_XTX_Q3_DOWN_PAIR=0
export STRATA_XTX_Q4_DENSE=1
export STRATA_XTX_Q4_NIBBLE=1
export STRATA_XTX_Q4_NIBBLE_SCOPE=all
export STRATA_XTX_Q4_PLANES=1
export STRATA_XTX_Q4_T8_EARLY=1
export STRATA_XTX_Q4_T8_PLANE=1
export STRATA_XTX_Q6_DENSE=0
export STRATA_XTX_ROUTER59=1
export STRATA_XTX_T8_EARLY62=1
export STRATA_XTX_T8_WAVE62=1
```

其中 `STRATA_XTX_FIXED_K63_PLAN` 控制 40 层每层激活的专家数，从 5 到 8 不等、均值 6.00。如果想保留原版每层 8 个专家的质量，可以删掉这三个 `FIXED_K63` 变量。

启动参数与 [deploy/__main__.py](../deploy/__main__.py) 保持一致，经由上游 `Strata` 的 `terminal/` 服务层托管：

- `--pack <root>/pack`、`--native <root>/trunk40.gguf`、`--native-dense-gguf <root>/trunk40.gguf`
- `--ple-gguf <root>/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`、`--ple-io anon`
- `--expert-profile <root>/profile.bin`、`--expert-cache auto`、`--mmap-experts`、`--pcie-frac 0`
- `--prefill 2048`、`--max-context 270336`、`--kv int8`、`--vram-reserve-mib 1024`、`--no-prefill-borrow`
- `--prompt-cache 4`、`--conversation-cache-mib 2048`、`--conversation-cache-slots 4`、`--conversation-cache-min-tokens 4096`
- `--mtp-draft-vocab deploy/assets/draft81.bin`、`--spec 7`、`--spec-min-p 0.5`
- 采样默认值：`temperature=0.7`、`top_p=0.95`、`top_k=20`、`min_p=0.05`、`presence_penalty=0.0`

## 可选：单卡双引擎共驻与 Auto 分流

本仓库 [deploy/](../deploy) 目录收录了双引擎共驻和分流脚本：

- [deploy/dual_process.py](../deploy/dual_process.py)：拉起并管理 Strata 单路和 Radiance 批量两个子进程
- [deploy/fast_dispatch.py](../deploy/fast_dispatch.py)：监听 18000 端口的网关，空闲时首条请求等待 10 ms，无并发则走单路，有并发则走批量
- [deploy/q4engines.py](../deploy/q4engines.py) 与 [deploy/q4runtime.py](../deploy/q4runtime.py)：Radiance 2.14.0 批量权重准备逻辑，主权重为 `davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4-DFlash2`，草稿替换为 `quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent`
- [deploy/q4_collector.py](../deploy/q4_collector.py)、[deploy/q4_relay.py](../deploy/q4_relay.py)、[deploy/q4_sample.py](../deploy/q4_sample.py)：采集、中继与采样辅助脚本

[deploy/bundle.json](../deploy/bundle.json) 里记录的 `.tar.xz` 文件名和哈希对应本地预编译打包清单，仓库内不包含这些二进制压缩包。自行编译后，按本地实际路径调整即可。
