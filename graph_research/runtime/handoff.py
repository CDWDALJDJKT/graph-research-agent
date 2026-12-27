"""Preserve the bounded native searcher's strong retrieval trajectory.

At the handoff only, ask a reader for a literal bridge and an open relation.
A grounded, novel pivot can spend one of the unused actions. Optionally,
a second reader sees the source ledger alone, with adjudication on disagreement.
Never reopen a completed native submission. No benchmark labels enter inference.
"""
from pathlib import Path
import os,sys,json
import aiohttp
from graph_research.graph.common import Run,user,pack,text_of,ANSWER,citation_ids,exact,norm
from graph_research.graph.graph import FORM,READ,Step,render,keys,Frontier
from graph_research.graph.baselines import qwen
import graph_research.graph as v2search
from . import run, research as ref, reserve, scout, claims
from .fresh import single_use

async def extend(r,ctx):
    if not ctx.left_search or not r.docs or ctx.left_in<20900 or ctx.left_out<1500:return
    seen='\n'.join(q[:110] for q,_ in r.searches)
    prefix='Question: '+r.question+'\nAlready searched:\n'+seen
    docs=r.ordered()
    msg=pack(ctx,prefix,r.rows(docs),READ,min(7800,ctx.left_in-14900))
    ans=text_of(await ctx.ask('read_gap',msg,cap=224,schema=FORM))
    selected={k:r.docs[k] for k in docs if f'[{k}] '+r.docs[k] in msg[0]['content']}
    step=Step.read(len(r.searches),None,'',selected,render(ans),r.question)
    pivot=step.next_query
    frontier=Frontier([],False)
    frontier.queries=[keys(q) for q,_ in r.searches]
    parents=[r.ranks[k][0][0] for k,_ in step.quotes]
    grounded=any((keys(t)-keys(r.question))&keys(pivot) for k,t in step.quotes)
    active=bool(grounded and norm(step.gap)!='done' and pivot and frontier.fresh(pivot))
    ctx.events.append(dict(kind='handoff_gap',parents=parents,grounded=bool(grounded),active=active))
    if active:
        before=set(r.docs)
        hits=await r.retrieve(pivot)
        ctx.events.append(dict(kind='search_node',node=step.index,parents=parents,
                               document_ids=[h['docid'] for h in hits],added=len(set(r.docs)-before),
                               quote_sources=[k for k,_ in step.quotes],next_query='',stop='handoff'))

async def check(r,ctx,draft):
    risk=scout.risk(r,text_of(draft))
    triggered=bool(risk and r.docs and ctx.left_in>=2700 and ctx.left_out>=980)
    ctx.events.append(dict(kind='check_evidence',verify=triggered))
    if not triggered:return draft
    header='Question: '+r.question
    msg=pack(ctx,header,r.rows(r.ordered()),'Check entity identities, dates and exclusions against the sources.\n'+ANSWER,
             min(10600,int(ctx.left_in*.61)))
    other=await claims.ClaimBudget.ask(ctx,'independent_read',msg,cap=840)
    b=text_of(other)
    a=text_of(draft)
    if not exact(b):return draft
    if not exact(a):return other
    if norm(exact(a))==norm(exact(b)):
        return other if not scout.risk(r,b) else draft
    if ctx.left_in<3200 or ctx.left_out<500:return draft
    prefix=header+'\nFirst proposal:\n'+a+'\nAlternative:\n'+b
    if ctx.count(prefix)>ctx.left_in-1450:return draft
    refs=citation_ids(a)+citation_ids(b)
    msg=pack(ctx,prefix,r.rows(r.ordered(prefer=refs)),
             'Resolve the disagreement using original evidence. Both proposals may be wrong.\n'+ANSWER,
             min(ctx.left_in-150,11500))
    vote=await claims.ClaimBudget.ask(ctx,'resolve_conflict',msg,cap=850)
    ctx.events.append(dict(kind='search_arbitration',changed=bool(exact(text_of(vote)) and
                           norm(exact(text_of(vote)))!=norm(exact(a)))))
    return vote if exact(text_of(vote)) else draft

class Delegate(reserve.Context):
    async def close(self):
        if self.args.method in ('handoff','handoff_dag'):
            await extend(self.run,self.inner)
        answer=await super().close()
        if self.args.method in ('handoff','handoff_check'):
            return await check(self.run,self.inner,answer)
        return answer

async def solve(method,item,ctx):
    if method=='bounded_qwen':return await reserve.solve(method,item,ctx)
    proxy=Delegate(ctx)
    r=proxy.run=reserve.Ledger(item,proxy)
    answer=await qwen(r,'qwen')
    if not answer and not proxy.final_invoked:answer=text_of(await proxy.close())
    return Run.finish(r,answer)

def build(a,*args,**kwargs):
    c=ref.Reserved(a,*args,**kwargs)
    if a.split=='bcp':
        assert a.retriever==ref.PORT
        c.backend='agentir4-prefix'
    return c

def fingerprint(a):
    assert a.method in ('bounded_qwen','handoff','handoff_dag','handoff_check')
    d=ref.fingerprint(a)
    for path in [Path(__file__),run.ROOT/'v2lab/fresh.py']:
        d[str(path.relative_to(run.ROOT))]=run.sha(path)
    return d

def main():
    os.umask(0o077)
    aiohttp.ClientSession=single_use
    run.Search=build
    run.fingerprint=fingerprint
    run.ingredients=ref.ingredients
    v2search.solve=solve
    from .batch import freeze_files,run_batch,plan
    op,name,f=sys.argv[1:]
    path=Path(f)
    if op=='freeze':return freeze_files([path],name)
    assert op=='run'
    if any(a.split not in run.DEV for a in plan(path,name)):
        config=json.loads((run.ROOT/'reports/gr2'/(name+'.json')).read_bytes())
        assert config['plans'][path.name]==path.read_text()
    run_batch(path,name)
if __name__=='__main__':main()
