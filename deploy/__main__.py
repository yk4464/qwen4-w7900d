"""在 W7900D 上运行 Qwen4 单路和多路服务。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def expert_pack(settings):
    name = settings.get('expert_pack', 'pack')
    if name not in ('pack', 'pack-xxs63-q2k'):
        raise ValueError('单路专家目录仅允许 pack 或 pack-xxs63-q2k')
    expected = '0' if name == 'pack' else '1'
    if settings['env'].get('STRATA_XTX_XXS63', '0') != expected:
        raise ValueError(f'{name} 需要 STRATA_XTX_XXS63={expected}')
    return name


def solo_config(root, engine, settings, state):
    terminal = engine / 'terminal'
    model = 'Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL'
    spec = int(settings['spec'])
    threshold = float(settings['min_p'])
    rt = root / 'rt-official-dense'
    weights = root / 'trunk40.gguf'
    pack = root / expert_pack(settings)
    env = dict(STRATA_XTX_Q4='1', STRATA_W7900D_Q4='1', STRATA_GDN_SPLIT='2',
               STRATA_NO_ARENA_THP='1', STRATA_MS_SLOTS_ON_CACHE='0',
               STRATA_BATCH_MTP='0', STRATA_BATCH_WINDOW_PLANNER='1', STRATA_BATCH_WINDOW_CAP='1',
               STRATA_PARALLEL_STICKY_S='0', STRATA_IO_THREADS='16', STRATA_KEEP_LEFTOVERS='1',
               OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1',
               XDG_CACHE_HOME=str(root / 'cache'), XDG_STATE_HOME=str(state / 'state'))
    for key, value in settings['env'].items():
        if not key.startswith('STRATA_') or not isinstance(value, str):
            raise ValueError('单路引擎参数无效')
        env[key] = value
    flags = ['--pack', pack, '--native', weights, '--native-dense-gguf', weights,
             '--ple-gguf', root / 'ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf',
             '--expert-profile', root / 'profile.bin', '--expert-cache', 'auto',
             '--prefill', settings['prefill'], '--max-context', 270336, '--kv', 'int8',
             '--vram-reserve-mib', 1024, '--ple-io', 'anon', '--pcie-frac', 0,
             '--no-prefill-borrow', '--prompt-cache', 4, '--conversation-cache-mib', 2048,
             '--conversation-cache-slots', 4, '--mmap-experts',
             '--mtp-draft-vocab', engine / 'assets/draft81.bin']
    if settings.get('no_lookup'):
        flags.extend(['--suffix-draft', 0, '--lookup-chain', 0])
    if 'short_read' in settings:
        flags.extend(['--short-read', int(settings['short_read'])])
    if 'park_min' in settings:
        flags.extend(['--conversation-cache-min-tokens', int(settings['park_min'])])
    return dict(exe=str(engine / 'out/strata'), cwd=str(terminal), tokenizer=str(pack/'tokenizer'),
                model_name=model, backend='hip', arch='qwen4exp_q4_lite', host='127.0.0.1',
                port=18002, parallel=1, open_browser=False, engine_silence_s=1200,
                engine_ready_s=240, answer_room=False, reasoning_budget_tokens=0,
                sampling=dict(temperature=settings['temperature'], top_p=.95, top_k=20,
                              min_p=.05, presence_penalty=0.),
                lib_dirs=['/opt/rocm/lib'], log=str(state / 'strata-device.log'), drafting='mtp',
                qwen4_mtp=str(rt), qwen4_mtp_mode='on', qwen4_mtp_spec=spec,
                qwen4_mtp_min_p=threshold, batch_telemetry=False,
                user_args=['--spec', str(spec), '--spec-min-p', str(threshold)],
                args=list(map(str, flags)), env=env)


def batch_config(weight, settings):
    import q4runtime as runtime

    batch = int(settings['batch'])
    model = {
        'model': str(weight), 'tp': 1, 'max-model-len': 270336,
        'max-num-seqs': int(settings['clients']), 'max-num-batched-tokens': batch,
        'kv-cache-dtype': settings['kv'], 'placement': 'all_vram', 'host-pool-mib': 0,
        'mm-max-patches': 0, 'ngram-placement': 'ram', 'embedding-placement': 'ram',
        'weight-prefetch': 'off', 'no-prefix-cache': True, 'prefix-cache-mib': 0,
        'checkpoint-slots': 0, 'prefill-span': 1, 'prefill-tail-snapshot': 'off',
        'prefill-interleave': 'auto:0.1', 'busy-prefill-chunk': min(512, batch),
        'temp': float(settings.get('temperature', 1.)), 'top-p': .95, 'min-p': .05, 'top-k': 20,
        'num-speculative-tokens': 7,
        'draft-window': 'fixed', 'draft-coupling': 'on', 'draft-verify': 'traversal',
        'draft-depth': 'adaptive', 'draft-depth-stop': .33, 'draft-depth-min': 2,
    }
    if settings.get('draft_lanes'):
        model['draft-max-lanes'] = int(settings['draft_lanes'])
    if settings.get('window_auto'):
        model.update({'draft-window': 'adaptive', 'draft-depth': 'fixed'})
        del model['draft-depth-stop'], model['draft-depth-min']
    return {'server': {'host': '127.0.0.1', 'port': 18003, 'api-key-env': 'Q4_BATCH_KEY'},
            'memory': {'gpu-headroom-mib': int(settings['headroom'])},
            'models': {runtime.MODEL: model}}


def batch_weight(meta, offline):
    import q4engines as engines
    import q4runtime as runtime

    if not offline:
        # 转换器与推理服务使用不同的插件接口，转换时只加载与它配套的版本。
        compat = runtime.unpack(meta['engines']['radiance']['agent']['converter_plugins'])
        return engines.agent_weights(dict(os.environ, RADIANCE_HOME=str(compat / 'out/radiance_home')))
    sha = meta['engines']['radiance']['agent']['packed_sha256']
    for folder in (runtime.ROOT, runtime.SCRATCH):
        path = folder / ('qwen4-agent-' + sha[:16] + '.rad')
        if path.is_symlink():
            raise RuntimeError(f'权重路径不能是软链接 {path}')
        if path.is_file():
            runtime.say('校验批量推理权重', path)
            runtime.verify(path, sha)
            return path
    raise FileNotFoundError('离线模式下缺少已合并的 Radiance 模型文件')


def run(opt):
    import q4engines as engines
    import q4runtime as runtime

    meta = engines.files()
    config = meta['dual']
    pack = expert_pack(config['solo'])
    eng = meta['engines']
    http = runtime.unpack(meta['http']) / 'pydeps'
    strata = runtime.unpack(eng['strata']['archive'])
    rad = runtime.unpack(eng['radiance']['archive']) / 'out'
    assets = strata / 'assets'
    sys.path[:0] = [str(assets), str(http)]
    os.environ.update(PYTHONPATH=str(http), ROCM_PATH='/opt/rocm', OPENBLAS_NUM_THREADS='1',
                      OMP_NUM_THREADS='8', PYTHONDONTWRITEBYTECODE='1',
                      LD_LIBRARY_PATH='/opt/rocm/lib:' + os.environ.get('LD_LIBRARY_PATH', ''))
    from solo_assets import prepare_solo
    from dual_process import run_pair
    import regex, jinja2, numpy, yaml, aiohttp
    for exe in [strata / 'out/strata', rad / 'bin/radiance']:
        engines.dependencies(exe, os.environ)
    if not opt.prepare:
        runtime.verify_platform()
    weight = batch_weight(meta, opt.offline)
    root = prepare_solo(runtime.SCRATCH / 'xtx-model', strata / 'terminal',
                        assets / 'draft81.bin', offline=opt.offline, mirror_first=True,
                        expert_pack=pack)
    runtime.say('已校验主模型、词表及两套草稿权重')
    if opt.prepare:
        return
    runtime.keyfile(True)
    state = runtime.STATE / 'dual'
    if state.is_symlink():
        raise RuntimeError('双引擎目录不可为软链接')
    state.mkdir(mode=0o700, exist_ok=True)
    if state.stat().st_uid != os.getuid():
        raise RuntimeError('双引擎目录所有者不符')
    state.chmod(0o700)
    solo = solo_config(root, strata, config['solo'], state)
    batch = batch_config(weight, config['batch'])
    runtime.say('本机 API 密钥文件', runtime.KEY)
    run_pair(solo, batch, rad_exe=rad / 'bin/radiance', rad_home=rad / 'radiance_home',
             state=state, front_key=runtime.KEY.read_text().strip(), front_port=opt.port,
             check_only=opt.check)


def main():
    import q4runtime as runtime

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare', action='store_true', help='仅准备并校验权重，不占用 GPU')
    modes.add_argument('--check', action='store_true', help='双引擎实机自检后退出')
    parser.add_argument('--offline', action='store_true', help='只复用已有本机文件，缺失时停止')
    parser.add_argument('--port', type=int, default=18000, help='本机 API 端口，默认 18000')
    opt = parser.parse_args()
    if not 1024 <= opt.port <= 65535 or opt.port in (18002, 18003):
        parser.error('前端端口需在 1024 到 65535 之间，且不能占用 18002 或 18003')
    with runtime.init():
        run(opt)


if __name__ == '__main__':
    main()
