"""Prefetch the pinned local BF16 judge into memory, then score sealed outputs."""
import os
from pathlib import Path
import json,os,sys,time,urllib.request,fcntl,subprocess

from .stage import LOG,ROOT,RUN,STOP,OUTPUT,ARCHIVE,stamp,invoke,command,registered,complete
from .host_service import release,online,status,start
from .audit import TARGETS
from graph_research.runtime.final_judge import budget


def wait_for(predicate,deadline=STOP-120,delay=45):
    while not predicate():
        if time.time()>=deadline:
            raise TimeoutError('station window')
        time.sleep(delay)


def load():
    if not status('weights'):
        start('weights')
    def loaded():
        if not status('weights'):
            raise RuntimeError('weight holder stopped, inspect log')
        return online('weights')
    wait_for(loaded)
    stamp('weight inventory ready')


def run_judge():
    assert all(not status(k) for k in ['gen0','gen1','dev','bcp'])
    tags=list(registered('v3_search'))
    for n in tags:
        complete(n)
    invoke('v3lab.audit','project')
    all_tags=tags+[n+'_draft' for n in TARGETS]
    window=budget(all_tags)
    if window>12288:
        raise RuntimeError(f'full inputs need larger context: {window}')
    if not status('judge'):
        start('judge')
    def running():
        if not status('judge'):
            raise RuntimeError('scoring service did not start')
        try:
            with urllib.request.urlopen('http://127.0.0.1:18903/v1/models',timeout=4) as r:
                model=json.load(r)['data'][0]
            assert model['id']=='Qwen/Qwen3-32B' and model['max_model_len']>=window
            return True
        except OSError:
            return False
    wait_for(running,deadline=time.time()+1400,delay=5)
    stamp('judge ready',window,len(all_tags))
    invoke('v2bench.judge_queue',*all_tags,'--port','18903','--parallel','68')
    for n in all_tags:
        path=ROOT/'reports/gr2/bcp/qwen3-32b-bf16'/n/'summary.json'
        assert json.loads(path.read_text())['n']==830
    release('judge')
    release('weights')
    stamp('no active scoring services')


def summarize():
    invoke('v3lab.audit','score')
    groups=['joint','shared','native','sdk','mask5','mask2','raser','legacy']
    def paired(filename,methods,seeds,*options):
        args=[]
        for name in methods:
            args+=['--group',name+'='+','.join('v3_'+name+str(s) for s in seeds)]
        invoke('v3report.paired',*args,*options,'--out',str(OUTPUT/filename))
    paired('primary',groups,[42,43])
    paired('prefix',['fixed','v2','prefixnative','prefixsdk','prefixmask','prefixlegacy'],[42])
    paired('permissions',['joint','fixed','legacy','prefixlegacy','manual5','manual2'],[42],'--allow-tool-gap')
    paired('controls',['joint','nosplit','noroute','noadopt','nointent','alwaysverify','alwayssearch','noharm',
                       'conf','maskoff','reserve'],[42])
    paired('cost',['joint','limit38','limit52','reserve'],[42],'--allow-input-gap')


def main():
    os.umask(0o077)
    os.chdir(ROOT)
    assert int(os.environ['GR2_STOP'])==STOP
    lock=(RUN/'score.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    op=sys.argv[1]
    if op=='follow':
        # RAM allocation is deferred until enough work has completed.
        wait_for(lambda:(ARCHIVE/'v3_joint43/time.jsonl').exists(),delay=120)
        load()
        wait_for(lambda:(LOG/'next.log').exists() and 'GENERATION COMPLETE' in (LOG/'next.log').read_text())
        run_judge()
        summarize()
    elif op=='judge':
        load()
        run_judge()
        summarize()
    elif op=='report':
        summarize()
    else:
        raise ValueError(op)
    stamp('DONE',op)


if __name__=='__main__':
    main()
