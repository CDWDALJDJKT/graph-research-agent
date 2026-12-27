"""Host handoff. Keep the official BF16 judge and its transport independent of inference."""
import json,os,signal,time,sys,subprocess
from pathlib import Path
from urllib.request import urlopen
from .lane import completed
from .run import ROOT,DEADLINE
from .service import stop,alive

RUNS=ROOT/'runs/gr2'
LOG=ROOT/'logs/gr2'
REPORT=ROOT/'reports/gr2'
PRIMARY='a4full a4native a4sdk a4cost a4fixed a4dag a4memory a4tool'
EXTRA='a4handoff a4branch a4check'
SENSITIVITY='a9full a9native a9sdk'
BM='b4graph b4qwen b4qcost b4sdk2 b4native b4reserve b4restore b4fixed b4dag b4memory'
OTHER='h4pinned h4native h4reserve h4restore h4graph h4qwen h4sdk h4fixed b9restore b4plain b4solo b4think2'
def stamp(s):
    print(time.strftime('%F %T'),s,flush=True)
def registry():
    choices=json.loads((REPORT/'handoff_decision.json').read_bytes())
    extra=EXTRA if choices['benefit'] and choices['time_ok'] else ''
    tags=' '.join([PRIMARY,extra,SENSITIVITY,BM,OTHER]).split()
    actual={p.parent.name for p in RUNS.glob('*/time.jsonl')
            if json.loads((p.parent/'manifest.json').read_bytes())['split']=='bcp'}
    if len(tags)!=len(set(tags)) or actual!=set(tags):
        raise RuntimeError(f'Unexpected submitted groups: {actual.symmetric_difference(tags)}')
    for name in tags:
        if not completed(name):raise ValueError('Incomplete '+name)
        mf=json.loads((RUNS/name/'manifest.json').read_bytes())
        fr=json.loads((REPORT/(mf['freeze']+'.json')).read_bytes())
        if len(mf['ids'])!=830 or fr['runs'][name]!=mf:raise ValueError('Invalid freeze '+name)
    return tags
def check_pid(pid,suffix):
    p=Path('/proc')/str(pid)
    args=(p/'cmdline').read_bytes().decode().rstrip('\x00').split('\x00')
    if (p.stat().st_uid!=os.getuid() or (p/'cwd').resolve()!=ROOT or
        args[0]!='timeout' or args[-len(suffix):]!=suffix):
        raise RuntimeError('Unexpected service identity')
def release():
    pid=int((RUNS/'agentir.pid').read_text())
    if alive(pid):
        check_pid(pid,['python','-u','-m','v2bench.agentir','cuda'])
        os.kill(pid,signal.SIGTERM)
    stop(18901)
    for _ in range(120):
        if not alive(pid):break
        time.sleep(1)
    if alive(pid):raise TimeoutError('AgentIR still active')
def cmd(*args):
    return [sys.executable,'-u','-m',*args]
def budget(tags):
    # No answer text, scores or labels go to the console.
    proc=subprocess.run(cmd('v2bench.judge_budget',*tags),capture_output=True,text=True)
    if proc.returncode:
        raise RuntimeError('Context inventory failed')
    print(proc.stdout,flush=True)
    lengths=[int(l.split()[-1]) for l in proc.stdout.splitlines() if 'min_window' in l]
    assert len(lengths)==len(tags)
    longest=max(lengths)
    return max(12288,((longest+1023)//1024)*1024)
def main():
    os.umask(0o077)
    if sys.argv[1:]!=['follow']:raise ValueError('Host follow mode only')
    while not (LOG/'handoff').read_text().rstrip().endswith('DONE handoff'):
        if time.time()>DEADLINE-20*3600:raise TimeoutError('check generation progress')
        time.sleep(15)
    tags=registry()
    stamp('All registered runs complete. '+str(len(tags))+' runs')
    release()
    stamp('Released generator and retrieval cards.')
    window=budget(tags)
    assert window<=40960
    with (LOG/'judge').open('xb') as out:
        service=subprocess.Popen(['bash','v2lab/judge.sh','prefetch2',str(window),'84'],
                stdout=out,stderr=out,stdin=subprocess.DEVNULL,start_new_session=True)
    stamp(f'judge PID={service.pid} prefetch2 window={window}')
    for _ in range(260):
        if service.poll() is not None:raise RuntimeError('Inspect judge launch log')
        try:
            with urlopen('http://127.0.0.1:18903/v1/models',timeout=4) as r:
                model=json.load(r)['data'][0]
            assert model['id']=='Qwen/Qwen3-32B' and model['max_model_len']>=window
            break
        except OSError:time.sleep(4)
    else:raise TimeoutError('Judge launch timeout')
    stamp('Starting official scorer with rolling cache prefill')
    with (LOG/'queue').open('xb') as out:
        subprocess.run(cmd('v2bench.judge_queue',*tags,'--parallel','68'),stdout=out,stderr=out,check=True)
    stamp('DONE judge')
if __name__=='__main__':main()
