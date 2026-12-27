"""One submission with in-budget recovery following interrupted generation.

Act only when no answer can be submitted. No judge input, replay, completed
answer replacement, additional search, cross-question cache or privileged data.
"""
import os,sys,json
from pathlib import Path
from . import research as ref
from .run import ROOT
from . import run,claims
from graph_research.graph.common import Run,pack,text_of,ANSWER
import graph_research.graph as v2search

class Capture:
    async def search(self,query,k=5):
        hits=await super().search(query,k)
        self.evidence.append((query,hits))
        return hits
class Plain(Capture,ref.External):pass
class Format(Capture,ref.Structured):pass

def base(method):
    return method.removeprefix('recover_')
def budget(a,*args,**kw):
    name=base(a.method)
    if name==a.method:return ref.budget(a,*args,**kw)
    cls=Format if ref.method(name) in ref.scout.METHODS+ref.links.METHODS and '_free' not in name else Plain
    ctx=cls(a,*args,**kw)
    ctx.evidence=[]
    if a.split=='bcp':
        if a.retriever==ref.PORT:ctx.backend='agentir4-prefix'
        if a.retriever==ref.trials.HYBRID:ctx.backend='qwen06-bm25-focus'
    return ctx

def fingerprint(a):
    out=ref.fingerprint(a)
    out['v2lab/recovery.py']=run.sha(Path(__file__))
    return out
def ingredients(a):
    assets=ref.ingredients(a)
    if base(a.method)=='sdk':
        p=run.BASE/'qwen_agent-0.0.27-py3-none-any.whl'
        assets[str(p.relative_to(run.ROOT.parent))]=run.sha(p)
    return assets

async def solve(m,x,ctx):
    name=base(m)
    result=await ref.solve(name,x,ctx)
    if name==m or result['status']=='completed' or result['pred'] or not ctx.evidence:return result
    if ctx.left_in<1500 or ctx.left_out<360:return result
    # Run.finish signals a missing or unclosed candidate; the caller has not yet
    # emitted an answer. Archive the stop and condition exactly one final read.
    if ctx.events[-1]['kind']!='search_final':raise ValueError('unexpected stop')
    ctx.events[-1]['kind']='no_submittable_draft'
    record=Run(x,ctx)
    for q,hits in ctx.evidence:
        i=len(record.searches)
        for pos,hit in enumerate(hits):
            k=str(hit['docid'])
            record.ranks.setdefault(k,[]).append((i,pos))
            record.docs.setdefault(k,hit['text'])
        record.searches.append((q,hits))
    ctx.events.append(dict(kind='recovery',remaining_in=ctx.left_in,remaining_out=ctx.left_out))
    prompt=pack(ctx,'Question: '+ctx.question,record.rows(record.ordered()),
                'Identify the target in the original sources. Answer briefly.\n'+claims.SPEC,
                min(ctx.left_in-96,ctx.window-1060,14600))
    answer=await ctx.ask('finalize_incomplete',prompt,cap=900,schema=claims.FORM,temperature=.25,top_p=.8)
    evt=ctx.events[-1]
    final=''
    if evt['kind']=='llm' and evt['reason']=='stop':
        final=claims.canonical(text_of(answer))
        evt['emitted']=final
    return record.finish(final)

if __name__=='__main__':
    os.umask(0o077)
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
                cfg=json.loads((ROOT/'reports/gr2'/(name+'.json')).read_bytes())
                assert cfg['plans'][path.name]==path.read_text()
            run_batch(path,name)
    else:raise ValueError(mode)
