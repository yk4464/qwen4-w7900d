"""推理后端、原始权重及离线格式转换。"""
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
import zipfile
import hashlib
from pathlib import Path
from q4runtime import (CTX,STRATA_CTX,MODEL_SLOTS,PRIVATE,ROOT,STATE,SCRATCH,KEY,MODEL,MAIN,DRAFT,RAD,
                       say,unpack,verify,get_file,fetch_weights,api,launch,ready,stop_created)

# 并发数决定调度上限，KV 总量按 384K 的完整会话数单独校验。
RADIANCE_SEQS=32
RADIANCE_FULL=5

def files():
    with zipfile.ZipFile(sys.argv[0]) as z:
        return json.loads(z.read("bundle.json"))

def dependencies(exe,env):
    if not exe.is_file() or not os.access(exe,os.X_OK):raise RuntimeError(f"引擎不可执行 {exe}")
    res=sp.run(['ldd',str(exe)],capture_output=True,text=True,env=env,timeout=30)
    if res.returncode or 'not found' in res.stdout:
        raise RuntimeError("请检查 ROCm 动态库 "+(res.stdout+res.stderr)[-900:])

def cache_file(path,size):
    if path.is_symlink():raise RuntimeError(f"缓存路径不能是软链接 {path}")
    if not path.exists():return False
    if not path.is_file() or path.stat().st_size!=size:
        raise RuntimeError(f"缓存文件类型或大小不符，未覆盖 {path}")
    return True

def publish_weight(target,output,size,sha):
    if not cache_file(target,size):raise RuntimeError(f"缺少待校验的权重 {target}")
    verify(target,sha)
    # 暂存文件与目标同盘。链接只在目标不存在时创建，避免覆盖已有文件。
    os.link(target,output)
    say("已校验并保存",output)
    return output

def cache_layout(free,size,draft_size):
    # 成品优先，小盘则只留下较小的草稿。容量不代表磁盘是否跨实例保留。
    usable=free-4*1024**3
    if usable>=size:return ROOT,SCRATCH
    return SCRATCH,ROOT if usable>=draft_size else SCRATCH

def agent_weights(env):
    spec=files()['engines']['radiance']['agent']
    info=spec['weights']
    sha=spec['packed_sha256']
    name='qwen4-agent-'+sha[:16]+'.rad'
    saved,local=ROOT/name,SCRATCH/name
    size=RAD[3]
    if cache_file(saved,size):
        say("校验工作区内的合并权重",saved)
        verify(saved,sha)
        return saved
    if cache_file(local,size):
        if cache_layout(shutil.disk_usage(ROOT).free,size,info[3])[0]==ROOT:
            say("复制并校验实例临时盘上的合并权重，保留原文件。")
            with tempfile.TemporaryDirectory(dir=ROOT) as td:
                target=Path(td)/name
                shutil.copyfile(local,target)
                return publish_weight(target,saved,size,sha)
        say("工作区不足以再存一份合并权重，使用临时盘成品；销毁后需要重建。")
        verify(local,sha)
        return local
    addon=unpack(spec['archive'])
    convert=addon/'bin/rad-convert'
    dependencies(convert,env)
    base=get_file(RAD,[Path('/var/tmp/q4-build/rad')],prefer_scratch=True)
    dest,draft_root=cache_layout(shutil.disk_usage(ROOT).free,size,info[3])
    output=dest/name
    if output==local:
        say("工作区放不下合并权重，成品使用实例临时盘，销毁后需要重建。草稿目录",draft_root)
    # 两种草稿都叫 model.safetensors，必须分目录缓存。
    draft=draft_root/('draft-'+info[4][:16])
    if draft.is_symlink():raise RuntimeError("草稿路径不能是软链接")
    draft.mkdir(exist_ok=True,mode=0o700)
    fetch_weights(info,draft)
    cfg=draft/'config.json'
    config=addon/'config.json'
    if cache_file(cfg,config.stat().st_size):
        verify(cfg,hashfile(config))
    else:
        with cfg.open('xb') as f:f.write(config.read_bytes())
    if shutil.disk_usage(output.parent).free<size+4*1024**3:
        raise RuntimeError(f"{output.parent} 空间不足，合并后需留出 4 GiB")
    say("保留主模型和共享输出头，替换 DFlash2 草稿并校验整个文件")
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        target=Path(td)/'agent.rad'
        sp.run([convert,draft,'--replace-draft',base,'--recipe',addon/'df2.recipe',
                '-o',target],cwd=addon,env=env,check=True)
        return publish_weight(target,output,size,sha)

def prepare_rad(engine,env,opt,port):
    import yaml
    exe=engine/'out/bin/radiance'
    home=engine/'out/radiance_home'
    env.update(RADIANCE_HOME=str(home))
    dependencies(exe,env)
    for lib in ('architectures/qwen4exp_fp8.so','kernels/libr3d.so','kernels/spechub.so'):
        dependencies(home/lib,env)
    weight=agent_weights(env) if opt.get('draft')=='agent' else get_file(RAD,[Path('/var/tmp/q4-build/rad')])
    m={'model':str(weight),'tp':1,'max-model-len':CTX,'max-num-seqs':RADIANCE_SEQS,
       'max-num-batched-tokens':opt.get('ub',4096),'kv-cache-dtype':'i8',
       'num-speculative-tokens':opt.get('spec',7),'draft-window':opt.get('window','adaptive'),
       'ngram-placement':opt.get('table','ram'),'embedding-placement':'vram',
       'prefix-cache-ttl':0,'prefix-cache-mib':opt.get('cache',11264),'checkpoint-slots':opt.get('cp',48),
       'checkpoint-draft-window':True,'temp':1.0,'top-k':20,'top-p':0.95,'min-p':0.05,
       'draft-coupling':'on','draft-verify':opt.get('verify','traversal'),
       'prefill-interleave':opt.get('interleave','auto:0.1')}
    m.update(opt.get("extra",{}))
    cfg={'server':{'host':'127.0.0.1','port':port,'api-key-env':'QWEN_PRIVATE_KEY'},
         'scheduler':{'drain-timeout':1800,'load-timeout':2400},
         'memory':{'gpu-headroom-mib':opt.get('reserve',768)},'models':{MODEL:m}}
    conf=STATE/f'radiance-{port}.yaml'
    conf.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
    env.update(opt.get("env",{}))
    return [str(exe),'--config',str(conf)],engine

def hashfile(p):
    with p.open("rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prepare_strata(engine,http,env,opt,port):
    exe=engine/'out/strata'
    dependencies(exe,env)
    main=get_file(MAIN)
    draft=get_file(DRAFT,[Path('/var/tmp/q4-build/df2')])
    env['STRATA_GGUF_PY']=str(engine/'gguf-py')
    env['PYTHONPATH']=str(engine/'gguf-py')+os.pathsep+env['PYTHONPATH']
    output=SCRATCH/('packed-'+MAIN[4][:10]+'-'+DRAFT[4][:10])
    if not output.exists():
        if shutil.disk_usage(SCRATCH).free<24*2**30:raise RuntimeError("临时盘不足 24 GiB，无法拆分原有 GGUF")
        say("首次准备主模型和 DFlash2，生成独立缓存。")
        with tempfile.TemporaryDirectory(dir=SCRATCH) as td:
            folder=Path(td)/'data'
            folder.mkdir()
            def run(tool,*args):
                sp.run([sys.executable,'-u',str(engine/'tools'/tool),*map(str,args)],env=env,cwd=engine,check=True)
            run('qwen4_split_gguf.py','--gguf',main,'--out',folder/'main.gguf')
            run('iq_pack.py','--gguf',folder/'main.gguf','--out',folder/'pack','--compat-bf16')
            run('dflash2_pack.py',draft,http/'df2/config.json',folder/'df.pack')
            check_shapes(folder)
            digest={str(p.relative_to(folder)):hashfile(p) for p in folder.rglob('*') if p.is_file()}
            (folder/'hashes.json').write_text(json.dumps(digest))
            folder.rename(output)
    else:
        check_shapes(output)
        cached=json.loads((output/'hashes.json').read_text())
        if not {'main.gguf','df.pack','pack/dense.bin','pack/tokenizer/tokenizer.json'}.issubset(cached):
            raise RuntimeError("缓存索引不完整")
        for rel,sha in cached.items():
            p=output/rel
            if p.is_symlink() or not p.resolve().is_relative_to(output.resolve()):raise RuntimeError("缓存路径异常")
            verify(p,sha)
    args=['--pack',output/'pack','--native',output/'main.gguf','--native-dense-gguf',output/'main.gguf',
          '--ple-gguf',main,'--expert-profile',http/'profile40.bin','--expert-cache','auto','--prefill',opt.get('pf',8192),
          '--max-context',STRATA_CTX,'--batch-context',STRATA_CTX,'--kv','int8','--vram-reserve-mib',opt.get('reserve',768),
          '--ple-io','ram','--pcie-frac','0','--mtp-draft-vocab',engine/'rdna3/draft_vocab_zh60k.bin',
          '--no-prefill-borrow',*opt['args']]
    switches={'STRATA_NO_ARENA_THP':'1','OMP_NUM_THREADS':'8','OPENBLAS_NUM_THREADS':'1',
              'STRATA_MS_SLOTS_ON_CACHE':'0','STRATA_Q4_OWN_DF2':'1','STRATA_BATCH_DF2':'1',**opt['env']}
    online=STATE/f'strata-{port}.ready'
    cfg={'exe':str(exe),'cwd':str(engine),'tokenizer':str(output/'pack/tokenizer'),'model_name':MODEL,
         'backend':'hip','arch':'qwen4exp_q4_lite','host':'127.0.0.1','port':port,'parallel':MODEL_SLOTS,
         'open_browser':False,'engine_silence_s':2400,'answer_room':False,'reasoning_budget_tokens':0,
         'sampling':{'temperature':1.0,'top_p':0.95,'top_k':20,'min_p':0.05,'presence_penalty':0.0},
         'lib_dirs':['/opt/rocm/lib'],'log':str(STATE/f'strata-{port}.log'),
         'user_args':['--spec',str(opt['spec']),'--draft-conf',str(opt['conf'])],
         'dflash2':{'pack':str(output/'df.pack'),'family':'qwen4','tap':'block-input'},
         'drafting':'dflash2','env':switches,'args':list(map(str,args))}
    # 仅在启动进程时生成含密钥的私有配置，打包时没有密钥。
    conf=STATE/f'strata-{port}.json'
    cmd=[sys.executable,'-u','-m','serve.server','--config',str(conf),'--engine','strata','--host','127.0.0.1',
         '--port',str(port),'--offline','--ready-file',str(online)]
    return cmd,engine,(conf,cfg,online)

def check_shapes(d):
    for rel,n in [('main.gguf',21927608096),('df.pack',539374592),('pack/dense.bin',809652736)]:
        if (d/rel).stat().st_size!=n:raise RuntimeError('权重转换后文件大小不符合预期 '+rel)

def prepare(name,port=PRIVATE):
    manifest=files()
    record=manifest['engines'][name]
    http=unpack(manifest['http'])
    engine=unpack(record['archive'])
    env=os.environ.copy()
    env.update(ROCM_PATH='/opt/rocm',LD_LIBRARY_PATH='/opt/rocm/lib:'+env.get('LD_LIBRARY_PATH',''),
               PYTHONPATH=str(http/'pydeps'),HF_HUB_OFFLINE='1',XDG_CACHE_HOME=str(SCRATCH/'cache'),
               OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    sp.run([sys.executable,'-c','import aiohttp,yaml,numpy'],check=True,env=env,cwd=engine)
    if name=='strata':
        cmd,work,private_cfg=prepare_strata(engine,http,env,record['options'],port)
    else:
        cmd,work=prepare_rad(engine,env,record['options'],port)
        private_cfg=None
    return cmd,work,env,http,private_cfg

def check_radiance(port):
    stats=api('/stats',port)
    if stats['max_num_seqs']!=RADIANCE_SEQS:raise RuntimeError("实际并发上限与配置不一致")
    if stats['kv_tokens_max']<RADIANCE_FULL*CTX:raise RuntimeError("实际 KV 缓存不足以支持五路完整上下文")
    say("并发上限",stats['max_num_seqs'],"每路上下文",CTX,"共享 KV 容量",stats['kv_tokens_max'])

def start_backend(name,prepared,port=PRIVATE):
    cmd,work,env,http,private_cfg=prepared
    key=KEY.read_text().strip()
    if private_cfg:
        conf,cfg,online=private_cfg
        online.unlink(missing_ok=True)
        cfg["api_key"]=key
        conf.write_text(json.dumps(cfg))
        conf.chmod(0o600)
    else:env['QWEN_PRIVATE_KEY']=key
    log=STATE/f"{name}-{port}.start.log"
    process=launch(cmd,env,work,log)
    try:
        say("加载",name,"进程号",process.pid)
        ready(process,port,log,420)
        if name=='strata':
            slots=api('/slots',port)
            if len(slots)!=MODEL_SLOTS or min(s['n_ctx'] for s in slots)<STRATA_CTX:raise RuntimeError("实际会话容量不足")
        else:
            check_radiance(port)
        return process
    except BaseException:
        stop_created(process)
        raise
