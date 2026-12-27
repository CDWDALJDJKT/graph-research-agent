"""Launch only local project services with a bounded lifetime and owner verification."""
from pathlib import Path
import os,sys,time,json,signal,subprocess,urllib.request,shutil

ROOT=Path(__file__).resolve().parents[1]
STOP=1798305420
RUN=ROOT/'runs/gr3'
LOG=ROOT/'logs/gr3'
PORTS={'gen0':18901,'gen1':18902,'dev':18908,'bcp':18907,'judge':18903,'weights':0}


def process(pid):
    p=Path(f'/proc/{pid}')
    if not p.exists():
        return None
    stat=(p/'stat').read_text().split(') ')[1].split()
    if stat[0]=='Z':
        return None
    return dict(pid=pid,born=stat[19],uid=p.stat().st_uid,cwd=str((p/'cwd').resolve()))


def online(name):
    port=PORTS[name]
    if not port:
        return 'READY Qwen/Qwen3-32B' in Path(json.loads((RUN/(name+'.json')).read_text())['log']).read_text(errors='replace')
    try:
        endpoint='/v1/models' if port<18905 else '/health'
        with urllib.request.urlopen(f'http://127.0.0.1:{port}'+endpoint,timeout=5) as r:
            d=json.load(r)
        if port<18905:
            return d['data'][0]['id']==('judge' if name=='judge' else 'q4')
        return d['backend']==('agentir4-train' if name=='dev' else 'agentir4-prefix')
    except OSError:
        return False


def status(name):
    meta=RUN/(name+'.json')
    if not meta.exists():
        return None
    owner=json.loads(meta.read_text())['owner']
    if process(owner['pid'])!=owner:
        return None
    if owner['cwd']!=str(ROOT) or owner['uid']!=os.getuid() or os.getpgid(owner['pid'])!=owner['pid']:
        raise RuntimeError('unknown service')
    return owner['pid']


def release(name):
    pid=status(name)
    if pid:
        print('stopping',name,pid,flush=True)
        os.killpg(pid,signal.SIGTERM)
        for _ in range(120):
            if not status(name):
                time.sleep(4)
                return
            time.sleep(1)
        raise RuntimeError('service did not stop')


def start(name):
    if time.time()>STOP-600 or shutil.disk_usage(ROOT).free<8*2**30:
        raise RuntimeError('time/disk boundary')
    if status(name):
        print('already running',name)
        return
    if PORTS[name] and online(name):
        raise RuntimeError('unmanaged service at port')
    env=dict(os.environ,GR2_STOP=str(STOP),GR2_DECODE='1',OPENBLAS_NUM_THREADS='4',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1')
    cards={'gen0':[0],'gen1':[1],'judge':[0,1],'dev':[1],'bcp':[1],'weights':[]}[name]
    for c in cards:
        free=int(subprocess.check_output(['nvidia-smi','-i',str(c),'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        if free<23400:
            raise RuntimeError(f'GPU {c} not idle')
    if name in ('dev','bcp'):
        env['CUDA_VISIBLE_DEVICES']='1'
        cmd=[sys.executable,'-u','-m']+(['v3lab.devservice'] if name=='dev' else ['v2bench.agentir','cuda'])
    elif name=='weights':
        # Reuse pinned file metadata. Recover the old RAM symlinks only after V2 ended.
        d=ROOT/'private/gr2/models/judge'
        if any(f.is_file() for f in d.glob('*.safetensors')):
            raise ValueError('existing live weight reservation')
        if int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<135*2**20:
            raise MemoryError('insufficient shared memory headroom')
        code=(ROOT/'v2lab/shards.py').read_text().replace('1797947100',str(STOP))
        cmd=[sys.executable,'-u','-c',code,'Qwen/Qwen3-32B',str(d),'--ram']
    else:
        judge=name=='judge'
        path='v2lab/judge.sh' if judge else 'v2lab/serve.sh'
        body=(ROOT/path).read_text().replace('1797947100',str(STOP)).replace('runs/gr2/service','runs/gr3/service')
        cmd=['bash','-c',body,path]+(['prefetch2','12288','84'] if judge else [name[-1],'q4','32768','32','0.88'])
    path=LOG/(name+'-'+str(int(time.time()))+'.log')
    with path.open('xb') as log:
        p=subprocess.Popen(['timeout','-k','90',str(int(STOP-time.time())),*cmd],env=env,cwd=ROOT,
                            stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    rec=dict(owner=process(p.pid),log=str(path),started=time.time(),deadline=STOP)
    (RUN/(name+'.json')).write_text(json.dumps(rec))
    print('started',name,rec,flush=True)


def main():
    os.umask(0o077)
    RUN.mkdir(exist_ok=True,parents=True)
    LOG.mkdir(exist_ok=True,parents=True)
    action,*names=sys.argv[1:]
    for n in names or list(PORTS):
        assert n in PORTS
        if action=='start':
            start(n)
        elif action=='stop':
            release(n)
        elif action=='status':
            pid=status(n)
            print(n,pid,online(n) if pid else '-')
        else:
            raise ValueError(action)


if __name__=='__main__':
    main()
