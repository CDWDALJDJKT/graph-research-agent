"""Replay sealed diagnostics sequentially after the main scoring service.

On the local host reuse read-only references to the 17 already verified
RAM-backed shards, not a second download. Never touch the original model links.
For a fresh installation, run 'replay' directly against the normal local judge.
"""
import os
import contextlib, os, sys, time, tempfile, subprocess, signal, json, urllib.request
from pathlib import Path
from graph_research.agent.host_service import ROOT, RUN, STOP, LOG, status, online
from graph_research.agent.stage import stamp, invoke
from graph_research.runtime.final_judge import budget
from graph_research.runtime.run import sha
from .review import TAGS, SUFFIX, read

NAMES=[t+SUFFIX for t in TAGS]
BASE=ROOT/'private/gr2/models/judge'


def ready():
    try:
        with urllib.request.urlopen('http://127.0.0.1:18903/v1/models',timeout=4) as r:
            m=json.load(r)['data'][0]
        assert m['id']=='Qwen/Qwen3-32B' and m['max_model_len']>=12288
        return True
    except OSError:
        return False


def replay():
    assert ready() and budget(NAMES)<=12288
    invoke('v2bench.judge_queue',*NAMES,'--port','18903','--parallel','68')
    for tag in NAMES:
        assert read(ROOT/'reports/gr2/bcp/qwen3-32b-bf16'/tag/'summary.json')['n']==830
    invoke('v3report.review','report')
    stamp('finished exploratory replays')


def run_after_main():
    # No additional judge requests until all main results are complete.
    assert status('weights') and online('weights') and status('judge')
    owner=read(RUN/'weights.json')
    meta={r['Path']:r for r in read(BASE/'source.json')}
    shards=set(read(BASE/'model.safetensors.index.json')['weight_map'].values())
    assert len(shards)==17
    with contextlib.ExitStack() as stack:
        path=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT/'private/gr3',prefix='review-')))
        for p in BASE.iterdir():
            if p.name in shards:
                f=stack.enter_context(p.open('rb'))
                assert os.fstat(f.fileno()).st_size==meta[p.name]['Size']
                (path/p.name).symlink_to('/proc/'+str(os.getpid())+'/fd/'+str(f.fileno()))
            elif p.is_file() and p.suffix in ('.json','.txt','.jinja'):
                (path/p.name).symlink_to(p)
        stamp('read-only shard references ready, waiting for main evaluation')
        while 'no active scoring services' not in (LOG/'score.log').read_text():
            if (time.time()>STOP-4*3600 or read(RUN/'weights.json')!=owner
                or 'Traceback' in (LOG/'score.log').read_text()):
                raise RuntimeError('check main run')
            time.sleep(40)
        for k in ['gen0','gen1','dev','bcp','judge','weights']:
            assert not status(k)
        if int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<80*2**20:
            raise MemoryError('low headroom')
        assert not ready()
        for file in shards:
            assert sha(path/file)==meta[file]['Sha256']
        stamp('weights verified')
        script=(ROOT/'v2lab/judge.sh').read_text()
        assert script.count('model=$base/models/judge')==1
        body=script.replace('1797947100',str(STOP)).replace('runs/gr2/service','runs/gr3/reviewservice')
        body=body.replace('model=$base/models/judge','model="$REPLAY_MODEL"')
        env=dict(os.environ,REPLAY_MODEL=str(path),GR2_STOP=str(STOP),GR2_DECODE='1',OPENBLAS_NUM_THREADS='4')
        # Same serving script checks each GPU for idleness before startup.
        with (LOG/('replay-judge-'+str(int(time.time()))+'.log')).open('xb') as log:
            service=subprocess.Popen(['timeout','-k','90',str(min(14400,int(STOP-time.time()-90))),
                                      'bash','-c',body,'v2lab/judge.sh','prefetch2','12288','84'],
                                     cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                     stderr=log,start_new_session=True)
            stamp('review service started',service.pid)
            try:
                for _ in range(270):
                    if service.poll() is not None:
                        raise RuntimeError('review service stopped')
                    if ready():
                        break
                    time.sleep(5)
                replay()
            finally:
                if service.poll() is None:
                    os.killpg(service.pid,signal.SIGTERM)
                    service.wait(timeout=150)
                stamp('review service released')


if __name__=='__main__':
    os.umask(0o077)
    assert int(os.environ['GR2_STOP'])==STOP and time.time()<STOP-600
    if sys.argv[1:] == ['after-main']:
        run_after_main()
    elif sys.argv[1:] == ['replay']:
        replay()
    else:
        raise ValueError('use after-main or replay')
