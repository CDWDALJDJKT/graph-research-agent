"""Collect matched outcomes using only the answer-free published train inputs."""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

import aiohttp
from .prepare import D,read_rows,data,hashed
from .evidence import Search
from .search import collect
from graph_research.runtime.runtime import DEADLINE,get_model

ROOT=Path('runs/gr3')
SOURCES=['v3lab/'+p+'.py' for p in ('collect','search','evidence','devservice','prepare','index','station')]
SOURCES+=['v2lab/'+p+'.py' for p in ('claims','reserve','runtime','transport')]
SOURCES+=['v2search/graph.py','v2search/common.py','v2bench/agentir.py']


async def run(a):
    path=ROOT/a.tag
    path.mkdir(exist_ok=True,parents=True)
    lock=(path/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=json.loads((D/'manifest.json').read_text())
    file=D/(a.split+'.jsonl')
    assert data.sha(file)==cfg['files'][a.split]
    items=list(read_rows(file))[a.offset:][:a.limit or None]
    assert items and all(set(x)=={'question','qid'} for x in items)
    ids=[x['qid'] for x in items]
    assert len(set(ids))==len(ids)
    index=json.loads((D/'index.json').read_text())
    ref=dict(config=vars(a),source_sha=data.sha(file),index=index,
             ids=ids,sources={k:data.sha(Path(k)) for k in SOURCES})
    p=path/'manifest.json'
    if p.exists():
        assert json.loads(p.read_text())==ref,'do not mix changed policy outputs'
    else:
        for f in SOURCES:
            dest=path/'src'/f
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,dest)
        p.write_text(json.dumps(ref))
    out=path/'paired.jsonl'
    done=set()
    if out.exists():
        for r in read_rows(out):
            assert r['qid'] not in done and r['qid'] in ids
            done.add(r['qid'])
    start=time.monotonic()
    queue=asyncio.Queue()
    for x in items:
        if x['qid'] not in done:
            queue.put_nowait(x)
    get_model('q4')
    print(time.strftime('%F %T'),a.tag,'resume',len(done),len(ids),flush=True)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True),
            timeout=aiohttp.ClientTimeout(total=720,connect=20),trust_env=False) as http:
        async with http.get('http://127.0.0.1:18908/health') as res:
            d=await res.json()
            assert d['backend']=='agentir4-train' and d['vectors']==index['vectors']
        async with http.get('http://127.0.0.1:18901/v1/models') as res:
            assert (await res.json())['data'][0]['id']=='q4'
        async def worker():
            while not queue.empty():
                if time.time()>=DEADLINE-60 or shutil.disk_usage(ROOT).free<8*2**30:
                    raise RuntimeError('resource boundary')
                x=queue.get_nowait()
                ctx=Search(a,x,http,18901)
                # Assignment known before inference. No development or evaluation labels.
                bucket=int(hashed('method-v3:'+x['qid'])[:8],16)%8
                mode=a.tool
                if mode=='balanced':
                    mode='auto' if bucket%2==0 else 'prefix'
                ctx.mode=mode
                t=time.monotonic()
                result=await collect(ctx,x,memory=mode=='auto',single=a.single)
                result['wall']=round(time.monotonic()-t,3)
                assert all(result['base_cost'][k]+p['cost'][k]<=getattr(a,k)
                           for k in ['ipt','opt','searches'] for p in result['paths'].values())
                with out.open('a') as f:
                    f.write(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n')
                done.add(x['qid'])
                if len(done) in (1,5,12) or len(done)%24==0:
                    print(time.strftime('%T'),len(done),'/',len(ids),'elapsed',round(time.monotonic()-start,2),flush=True)
        await asyncio.gather(*(worker() for _ in range(a.concurrent)))
    assert done==set(ids)
    (path/'done.json').write_text(json.dumps(dict(n=len(ids),sha=data.sha(out),end=time.time())))
    print('DONE',a.tag,len(done),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['fit','valid'])
    p.add_argument('tag')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--concurrent',type=int,default=22)
    p.add_argument('--tool',choices=['balanced','prefix','auto'],default='balanced')
    p.add_argument('--single',action='store_true')
    p.set_defaults(method='paired',window=32768,ipt=65536,opt=6144,searches=6,model='q4',seed=42,retriever=18908)
    a=p.parse_args()
    assert a.tag.isidentifier()
    os.umask(0o077)
    asyncio.run(run(a))


if __name__=='__main__':
    main()
