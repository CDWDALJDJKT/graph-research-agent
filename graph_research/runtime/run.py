"""Restartable, local, single-answer runs. CLI permits subsets only for development or announced strata."""
import argparse,asyncio,json,os,fcntl,shutil,time,hashlib,re
from pathlib import Path
import aiohttp
from .runtime import ROOT,BASE,MODELS,DEADLINE,Reader,Search,train_documents,get_model
from graph_research.anchors.inputs import DATA,read
from graph_research.anchors.run import solve as v1
from graph_research.anchors.inputs import parse
from graph_research.anchors.runtime import answer_prompt
RUNS=ROOT/'runs/gr2'
DEV={'longdev','dev','mcdev','searchdev','multidev'}
SEARCH={'bcp','searchdev','multidev'}
SIZES={'dev':192,'longdev':96,'mcdev':48,'lb1':1150,'lb2':503,'hot':7405,'bcp':830,'searchdev':192,'multidev':96}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(data):
    return json.dumps(data,ensure_ascii=False,separators=(',',':'))
def fingerprint(a):
    dirs=['graphresearch','baselines','vendor/graphresearch','v2search' if a.split in SEARCH else 'v2reader']
    paths=[ROOT/'v2lab'/f for f in ['run.py','runtime.py','serve.sh']]
    if a.split=='bcp':
        paths.extend(ROOT/'v2bench'/f for f in ['bm25_service.py','LuceneBridge.java','download_bm25.py'])
    paths.extend(f for d in dirs for f in (ROOT/d).glob('*') if f.suffix in ['.py','.json','.jinja'])
    return {str(f.relative_to(ROOT)):sha(f) for f in paths}
def ingredients(a):
    d=MODELS[a.model]
    paths=[d/k for k in ['config.json','tokenizer_config.json','chat_template.jinja','generation_config.json'] if (d/k).is_file()]
    if a.split=='bcp':
        paths.extend([BASE/'indexes/bm25.sha256',BASE/'qwen_tokenizer/tokenizer.json',
                      BASE/'lucene/pyserini/resources/jars/anserini-1.1.1-fatjar.jar'])
    if a.method=='sdk':paths.append(BASE/'qwen_agent-0.0.27-py3-none-any.whl')
    if a.split=='multidev':paths.append(BASE/'multidocs.jsonl')
    return {str(f.relative_to(ROOT.parent)):sha(f) for f in paths}
def datasets(a):
    corpus=None
    if a.split=='bcp':
        file=BASE/'bcp/public.jsonl'
        items=[json.loads(l) for l in file.open()]
        if sha(file)!='0e661c41aaa35a1b3422505dc81b378d7fcee57946a57becdbdcae58d0aedf45':raise ValueError("BCP source changed")
        if any(set(x)!={'qid','question'} for x in items):raise ValueError('extra fields')
    elif a.split=='multidev':
        from graph_research.anchors.inputs import Counter,terms
        file=BASE/'multidev.jsonl'
        items=[json.loads(l) for l in file.open()]
        if any(set(x)!={'qid','question'} for x in items):raise ValueError('extra fields')
        docs=[json.loads(l) for l in (BASE/'multidocs.jsonl').open()]
        assert all(set(x)=={'docid','text'} for x in docs)
        corpus=docs,[Counter(terms(x['text'])) for x in docs]
    else:
        split='dev' if a.split=='searchdev' else a.split
        file=DATA/(split+'.jsonl')
        items=list(read(split))
        if a.split=='searchdev':
            corpus=train_documents(items)
            items=[dict(qid=x['id'],question=x['question']) for x in items]
    assert len(items)==SIZES[a.split]
    if a.multi:
        assert a.split in ['lb1','lb2']
        items=[x for x in items if x['task'] in ('hotpotqa','2wikimqa','musique') or x.get('domain')=='Multi-Document QA']
        assert len(items)==(600 if a.split=='lb1' else 125)
    if a.offset or a.limit:
        if a.split not in DEV:raise ValueError('only training data may be sliced')
        items=items[a.offset:][:a.limit or None]
    return file,items,corpus

async def solve_docs(a,x,c):
    m=a.method
    if m.startswith('v2'):
        from graph_research.reader_v2 import solve
        return await solve(m,x,c)
    if m in ('strong','reflect','native','thinking'):
        # Best-effort single contiguous read, preserving all input when it fits.
        use_think=m in ('native','thinking')
        cap=min(c.left_out,8192 if use_think else 320)
        room=min(c.left_in,c.window-cap)-c.count(c.question)*2-320
        if m=='reflect':room=min(room,c.left_in//2-2*c.count(c.question)-460)
        if not x.get('docs') and (m=='native' or (len(x['context']) < 420000 and c.count(x['context'])<=room)):
            passages=c.trim(x['context'],room)
        else:
            passages=c.passage_text(c.order,room)
        hint='' if use_think else 'Read across the sources. Write at most 55 words of factual reasoning, then give your final response on a fresh line starting with "Answer: ".'
        if x.get('choices') and not use_think:
            hint='Compare all four options against the sources. Give at most 55 words of evidence, then use exactly the requested final line.'
        if x.get('docs') and not use_think:
            hint='Check the chain of evidence across the articles. Include precise support for each essential link in your final two lines.'
        p=answer_prompt(c,passages,hint=hint)
        raw=await c.ask(m,p,cap,thinking=use_think,temperature=0.6 if use_think else 0.,top_p=0.95)
        if m=='reflect':
            p=answer_prompt(c,passages,hint="Review your draft against the original evidence, correct any errors and return only the final response.\nDraft: "+raw)
            raw=await c.ask('review',p,180)
        if x.get('choices'):return parse(x,raw)
        ans=re.split(r'(?im)^\s*(?:\*\*)?(?:final )?answer\s*:\s*',raw)
        if len(ans)>1:raw='Answer: '+ans[-1].lstrip('* ')
        return parse(x,raw)
    return await v1(m,x,c)

async def execute(a):
    start=time.time()
    if not re.fullmatch(r'[\w-]+',a.tag):raise ValueError('invalid tag')
    out=RUNS/a.tag
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    search=a.split in SEARCH
    if a.ipt is None:a.ipt=65536 if search else 32000
    if a.opt is None:a.opt=3072 if search else 1536
    fn,items,docs=datasets(a)
    def key(x):return str(x['qid'] if search else x['id'])
    ids=[key(x) for x in items]
    assert len(set(ids))==len(ids)>0
    model=MODELS[a.model]
    conf={k:v for k,v in vars(a).items() if k not in ['ports','concurrent']}
    conf.update(ids=ids,source_sha256=sha(fn),code=fingerprint(a),ingredients=ingredients(a),tokenizer=sha(model/'tokenizer.json'),
                weights=sha(model/'source.json') if (model/'source.json').exists() else sha(model/'config.json'))
    manifest=out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=conf:raise ValueError('refusing to mix runs')
    else:
        if a.split not in DEV:
            reg=json.loads((ROOT/'reports/gr2'/f'{a.freeze}.json').read_text())
            if reg.get('runs',{}).get(a.tag)!=conf:raise ValueError('missing or different frozen run')
        for name in conf['code']:
            snap=out/'src'/name;snap.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,snap)
        manifest.write_text(dump(conf))
    pred=out/'pred.jsonl'
    trace=out/'trace.jsonl'
    prev={}
    if pred.exists():
        for line in pred.open():
            r=json.loads(line)
            assert r['id'] in ids and r['id'] not in prev
            prev[r['id']]=r
    if search:(out/'answers').mkdir(exist_ok=True)
    todo=asyncio.Queue()
    for x in items:
        if key(x) not in prev:todo.put_nowait(x)
    print(time.strftime('%F %T'),a.tag,len(prev),'done',todo.qsize(),'pending',flush=True)
    get_model(a.model)
    ports=[int(p) for p in a.ports.split(',')]
    done=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=950,connect=20),trust_env=False) as session:
        for port in ports:
            async with session.get(f'http://127.0.0.1:{port}/v1/models') as r:
                info=(await r.json())['data'][0]
                assert info['id']==a.model and info['max_model_len']>=a.window,(info['id'],info.get('max_model_len'))
        async def worker(port):
            while not todo.empty():
                if time.time()>DEADLINE or shutil.disk_usage(ROOT).free<4*2**30:raise RuntimeError("time or disk cap")
                x=todo.get_nowait()
                t=time.perf_counter()
                i=key(x)
                if search:
                    from graph_research.graph import solve
                    c=Search(a,x,session,port,docs)
                    response=await solve(a.method,x,c)
                    assert str(response['query_id'])==i
                    retrieval=[e for e in c.events if e.get('kind')=='retrieval']
                    assert set(response['retrieved_docids'])=={k for event in retrieval for k in event['docids']}
                    assert response['tool_call_counts']['search']==len(retrieval)==a.searches-c.left_search
                    assert re.fullmatch(r'[\w-]+',i)
                    (out/'answers'/(i+'.json')).write_text(dump(response))
                else:
                    c=Reader(a,x,session,port)
                    response=await solve_docs(a,x,c)
                llm=[ev for ev in c.events if ev.get('kind')=='llm']
                assert llm,'solver did not call model'
                count=lambda k:sum(e[k] for e in llm)
                row=dict(id=i,task=x.get('task',a.split),pred=response['pred'],sp=response.get('sp',[]),
                    ipt=count('ipt'),opt=count('opt'),calls=len(llm),latency=round(time.perf_counter()-t,4),
                    index_s=c.index_seconds,backend=c.backend,port=port,finish=time.time(),cuts=count('cut'),
                    unclosed=count('unclosed'),limit=sum(e['reason']=='length' for e in llm),
                    searches=a.searches-c.left_search,verify=sum('verif' in e['role'] or e['role']=='independent_read' for e in llm),
                    arbitrate=sum(e['role'] in ('resolve_conflict','resolve') for e in llm),
                    details=response.get('details',{}))
                assert row['ipt']==a.ipt-c.left_in and row['opt']==a.opt-c.left_out and min(c.left_in,c.left_out,c.left_search)>=0
                with trace.open('a') as f:f.write(dump(dict(id=i,events=c.events,indices=c.indices))+'\n')
                with pred.open('a') as f:f.write(dump(row)+'\n')
                done.append(row)
                if len(done) in (1,5,12) or len(done)%25==0:
                    print(time.strftime('%T'),len(done)+len(prev),'/',len(items),'s',round(time.time()-start,1),
                        'mean in/out/tools',*[round(sum(r[k] for r in done)/len(done),2) for k in ['ipt','opt','searches']],flush=True)
        await asyncio.gather(*(worker(p) for p in ports for _ in range(a.concurrent)))
    assert len(prev)+len(done)==len(items)
    log=dict(resumed=len(prev),completed=len(done),wall_s=round(time.time()-start,3),start=start,
             date=time.strftime('%F %T'),ports=ports,concurrent=a.concurrent,sha=sha(pred))
    with (out/'time.jsonl').open('a') as f:f.write(dump(log)+'\n')
    print('complete',log,flush=True)

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=SIZES)
    p.add_argument('method')
    p.add_argument('tag')
    p.add_argument('--model',default='q4',choices=MODELS)
    p.add_argument('--ports',default='18901')
    p.add_argument('--retriever',type=int,default=18905)
    p.add_argument('--concurrent',type=int,default=6)
    p.add_argument('--window',type=int,default=32768)
    p.add_argument('--multi',action='store_true')
    p.add_argument('--freeze',default='freeze')
    for k,d in [('ipt',None),('opt',None),('seed',42),('searches',6),('offset',0),('limit',0)]:
        p.add_argument('--'+k,type=int,default=d)
    return p

if __name__=='__main__':
    os.umask(0o077)
    asyncio.run(execute(parser().parse_args()))
