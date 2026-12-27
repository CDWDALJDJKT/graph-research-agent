"""Search experiments with independent, hashed registrations, not score-time rerouting."""
import os,sys, json
from pathlib import Path
from urllib.request import urlopen
from . import run, trials, links, claims, transport, scout, reserve
from .run import ROOT,BASE
from graph_research.retrieval.agentir import DIRECTORY
from .runtime import Search
import graph_research.graph as v2search

PORT=18907
EXTRA=('agentir.py','hybrid.py','dense.py','passages.py','bm25_service.py')

class Intent:
    async def _post(self,port,endpoint,payload):
        if endpoint=='search' and port==PORT:
            notes=getattr(self,'retrieval_clues',[]) if self.args.method.endswith('_intent') else []
            intent=self.question+('\nCheck these clues: '+' | '.join(notes) if notes else '')
            self.events.append(dict(kind='retrieval_intent',notes=len(notes),characters=len(intent)))
            payload={**payload,'intent':intent}
        return await super()._post(port,endpoint,payload)
class External(Intent,transport.QwenTransport):pass
class Structured(Intent,claims.ClaimBudget):pass
class Conventional(Intent,Search):pass
class Reserved(Intent,reserve.Bound):pass
def method(a):
    return a.removesuffix('_intent').removesuffix('_free')
def budget(a,*args,**kwargs):
    m=method(a.method)
    cls=External
    if m in links.METHODS or m in claims.NAMES or m in scout.METHODS:
        cls=Conventional if '_free' in a.method else Structured
    if m in reserve.METHODS:cls=Reserved
    c=cls(a,*args,**kwargs)
    if a.split=='bcp':
        if a.retriever==PORT:c.backend='agentir4-prefix'
        if a.retriever==trials.HYBRID:c.backend='qwen06-bm25-focus'
    return c
def fingerprint(a):
    assert a.split in run.SEARCH
    if a.split=='bcp' and a.retriever==PORT:
        code=trials.FPRINT(a)
        files=[ROOT/'v2bench'/p for p in EXTRA]+[ROOT/'v2lab'/p for p in
                ('claims.py','transport.py','contrast.py')]
    else:
        code=trials.fingerprint(a)
        files=[]
    files.extend([Path(__file__),ROOT/'v2lab/links.py',ROOT/'v2lab/trials.py',ROOT/'v2lab/scout.py',ROOT/'v2lab/reserve.py'])
    return {**code,**{str(p.relative_to(ROOT)):run.sha(p) for p in files}}
def ingredients(a):
    if a.split!='bcp' or a.retriever!=PORT:files=trials.ingredients(a)
    else:files=encoder_files(a)
    if a.method=='bounded_sdk':
        p=BASE/'qwen_agent-0.0.27-py3-none-any.whl'
        files[str(p.relative_to(ROOT.parent))]=run.sha(p)
    return files
def encoder_files(a):
    files=transport.ingredients(a)
    conf=DIRECTORY/'verified.sha256'
    with urlopen(f'http://127.0.0.1:{PORT}/health',timeout=30) as s:info=json.load(s)
    assert (info['documents'],info['snippet_tokens'],info['max_k'],info['backend'])==(100195,512,5,'agentir4-prefix')
    assert info['assets']==run.sha(conf)
    assert all(info['sources'][k]==run.sha(ROOT/'v2bench'/k) for k in EXTRA)
    files[str(conf.relative_to(ROOT.parent))]=run.sha(conf)
    return files
async def solve(m,x,c):
    if m in reserve.METHODS:return await reserve.solve(m,x,c)
    if method(m) in scout.METHODS:return await scout.solve(method(m),x,c)
    if method(m) in links.METHODS:return await links.solve(method(m),x,c)
    return await trials.search(m,x,c)
def main():
    run.fingerprint=fingerprint
    run.ingredients=ingredients
    run.Search=budget
    v2search.solve=solve
    from .batch import freeze_files,run_batch,plan
    mode,name,*files=sys.argv[1:]
    if mode=='freeze':freeze_files([Path(f) for f in files],name)
    elif mode=='run':
        for f in files:
            path=Path(f)
            if any(a.split not in run.DEV for a in plan(path,name)):
                conf=json.loads((ROOT/'reports/gr2'/(name+'.json')).read_bytes())
                assert conf['plans'][path.name]==path.read_text()
            run_batch(path,name)
    else:raise ValueError(mode)
if __name__=='__main__':
    os.umask(0o077)
    main()
