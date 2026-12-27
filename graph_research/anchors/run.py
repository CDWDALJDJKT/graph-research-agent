"""Restartable single-pass evaluation with immutable per-method inputs and private traces."""
import argparse, asyncio, json, os, hashlib, time, traceback, sys, fcntl, platform
from pathlib import Path
import aiohttp
from .inputs import ROOT, DATA, local_key, read
from .runtime import Context, direct

def sha(f):
    return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()

async def solve(method,x,ctx):
    if method in ('direct','hybrid'):
        return await direct(ctx,method=='hybrid')
    if method in ('goa','coa','ircot','mplm'):
        from baselines.external import solve as ext
        return await ext(method,x,ctx)
    from .system import research
    return await research(method,x,ctx)

def fingerprints(method):
    paths=['inputs.py','runtime.py','run.py']
    files=[ROOT/'graphresearch'/p for p in paths]
    if method=='goa':
        files.append(ROOT/'graphresearch/dense.py')
    if method not in ('direct','hybrid'):
        files+=sorted((ROOT/'baselines').glob('*.py'))
        files+=sorted((ROOT/'vendor/graphresearch').glob('*.py'))
    if method not in ('direct','hybrid','goa','coa','ircot','mplm'):
        files.extend(ROOT/'graphresearch'/f for f in ('system.py','evidence.py'))
    if method=='fusion':
        files.append(ROOT/'graphresearch/protocol.json')
    return {str(f.relative_to(ROOT)):sha(f) for f in files}

async def work(args):
    start=time.perf_counter()
    indexed=args.method!='direct'
    split=args.split
    out=ROOT/'runs/gr'/args.run
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    inp=DATA/(split+'.jsonl')
    expected={'dev':192,'lb1':1150,'lb2':503,'hot':7405,'longdev':96,'mcdev':48}[split]
    if not expected: raise ValueError('Empty set')
    if args.wait:
        while not inp.exists() or sum(1 for _ in inp.open('rb'))<expected:
            await asyncio.sleep(5)
    items=list(read(split))
    if len(items)!=expected or len(set(x['id'] for x in items))!=expected:
        raise ValueError('Bad input count or duplicate ID')
    if args.multi:
        assert split in ('lb1','lb2')
        tasks={'hotpotqa','2wikimqa','musique'}
        items=[x for x in items if x['task'] in tasks or x.get('domain')=='Multi-Document QA']
        assert len(items)==(600 if split=='lb1' else 125)
    if args.limit or args.offset:
        if split not in ('dev','longdev','mcdev'): raise ValueError('May slice only public development train examples')
        items=items[args.offset:args.offset+args.limit if args.limit else None]
    keys=[x['id'] for x in items]
    runconf=dict(method=args.method,split=split,multi=args.multi,ids=keys,source_sha256=sha(inp),
                 code=fingerprints(args.method),window=args.window,model='Qwen3-8B BF16',temperature=0,
                 seed=42,total_input=32000,total_output=1536,indexed=indexed,python=platform.python_version())
    if args.method=='goa':
        runconf['dynamic_encoder_device']=os.getenv('GR_DENSE_DEVICE','cpu')
    manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=runconf:
        raise ValueError('Resume refused: code, data or protocol changed')
    if not manifest.exists(): manifest.write_text(json.dumps(runconf,indent=2))
    name=out/'pred.jsonl'
    prev={}
    if name.exists():
        for line in name.open():
            row=json.loads(line)
            if row['id'] in prev or row['id'] not in keys: raise ValueError('duplicate or unknown prediction')
            prev[row['id']]=row
    todo=asyncio.Queue()
    for x in items:
        if x['id'] not in prev: todo.put_nowait(x)
    print(time.strftime('%F %T'),args.run,'resuming',len(prev),'remaining',todo.qsize(),flush=True)
    done=[]
    ports=[int(p) for p in args.ports.split(',')]
    limits=aiohttp.ClientTimeout(total=600,connect=20)
    async with aiohttp.ClientSession(timeout=limits,trust_env=False) as session:
        async def one(port):
            while not todo.empty():
                x=todo.get_nowait()
                if indexed and args.wait:
                    while not local_key(split,x).is_file():
                        await asyncio.sleep(2)
                t=time.perf_counter()
                ctx=Context(x,split,session,port,indexed=indexed,window=args.window)
                response=await solve(args.method,x,ctx)
                llm=[ev for ev in ctx.events if ev['kind']=='llm']
                if not llm: raise ValueError('Solver returned without model execution')
                row=dict(id=x['id'],task=x['task'],pred=response['pred'],sp=response.get('sp',[]),
                         ipt=sum(e['ipt'] for e in llm),opt=sum(e['opt'] for e in llm),
                         calls=len(llm),latency=round(time.perf_counter()-t,4),index_s=ctx.index_seconds,
                         backend=ctx.backend,port=port,finish=time.time(),cuts=sum(e['cut'] for e in llm),
                         verify=sum(e['role']=='verify' for e in llm),details=response.get('details',{}))
                if row['ipt']>ctx.first_in or row['opt']>ctx.first_out: raise ValueError('Budget exceeded')
                with (out/'trace.jsonl').open('a') as f:
                    f.write(json.dumps({'id':x['id'],'events':ctx.events,'indices':ctx.indices},ensure_ascii=False)+'\n')
                with name.open('a') as f:
                    f.write(json.dumps(row,ensure_ascii=False)+'\n')
                done.append(row)
                if len(done) in (1,4,10) or len(done)%50==0:
                    print(time.strftime('%T'),len(done)+len(prev),'/',len(items), 's',round(time.perf_counter()-start,1),
                          'mean in/out',*(round(sum(r[k] for r in done)/len(done),1) for k in ['ipt','opt']),flush=True)
        await asyncio.gather(*(one(p) for p in ports for _ in range(args.concurrent)))
    assert len(done)+len(prev)==len(items)
    summary=dict(resumed=len(prev),completed=len(done),wall_s=time.perf_counter()-start,
                 date=time.strftime('%F %T'),ports=ports,concurrent=args.concurrent,
                 mean_s=(time.perf_counter()-start)/max(len(done),1))
    with (out/'time.jsonl').open('a') as f:
        f.write(json.dumps(summary)+'\n')
    print('complete',summary,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['dev','longdev','mcdev','lb1','lb2','hot'])
    ap.add_argument('method')
    ap.add_argument('run')
    ap.add_argument('--ports',default='18791')
    ap.add_argument('--concurrent',type=int,default=8)
    ap.add_argument('--window',type=int,default=8192,choices=[8192,12288])
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--offset',type=int,default=0)
    ap.add_argument('--multi',action='store_true')
    ap.add_argument('--wait',action='store_true')
    asyncio.run(work(ap.parse_args()))

