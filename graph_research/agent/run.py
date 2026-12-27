"""Policy dispatch for blind, single-submit runs and independent policy development."""
from pathlib import Path
import os
import sys
import time
import json
import aiohttp

from graph_research.runtime import run, recovery, reserve, runtime, research
from graph_research.runtime.fresh import single_use
from graph_research.graph.common import exact, norm
from graph_research.graph.graph import synthesis
import graph_research.graph as v2search
from .prepare import D, read_rows
from .evidence import Search, Ledger
from .search import prefix, branch, actions
from .policy import BASE, accept
from .router import decide, SPLIT
import graph_research.masking as v3mask

BASE_SOLVE=research.solve
BASE_FILES=run.fingerprint
BASE_DATA=run.datasets
BASE_ING=run.ingredients
PROBE={'fit':2304,'valid':384}
# Chosen on the 384-question auto development replay before seeing fixed
# prefix replication or any formal V3 runs. Tie-break by mean token cost.
PENALTY=.012
ADOPT_MARGIN=.05


def parse(method):
    method=method.removeprefix('recover_')
    mode,ctrl=method.split('_',1)
    if mode not in ('prefix','auto','manual'):
        raise ValueError(mode)
    if mode=='manual' and not ctrl.startswith('mask'):
        raise ValueError(ctrl)
    return mode,ctrl


class Context(Search):
    async def ask(self,role,messages,cap=256,**kw):
        # Preserve raw V2 outputs for the exact historical graph condition.
        if parse(self.args.method)[1]=='v2' and role in ('synthesize','independent_read','resolve_conflict'):
            return await runtime.Search.ask(self,role,messages,cap,**kw)
        return await super().ask(role,messages,cap,**kw)


def datasets(a):
    if a.split not in PROBE:
        return BASE_DATA(a)
    f=D/(a.split+'.jsonl')
    assert run.sha(f)==json.loads((D/'manifest.json').read_text())['files'][a.split]
    items=list(read_rows(f))
    assert len(items)==PROBE[a.split] and all(set(x)=={'question','qid'} for x in items)
    assert a.retriever==18908 and not a.multi
    return f,items[a.offset:][:a.limit or None],None


def fingerprint(a):
    assert a.tag.startswith('v3_')
    if a.split=='bcp':
        assert a.retriever==18907 and not a.multi and not a.limit and not a.offset
        assert a.model=='q4' and a.searches==6 and a.ipt<=65536 and a.opt<=6144
    else:
        assert a.split in PROBE
    names=['run','search','policy','router','prepare','evidence','station','devservice','index']
    fs=[run.ROOT/'v3lab'/(p+'.py') for p in names]
    fs.extend(run.ROOT/'v2lab'/(p+'.py') for p in
              ['reserve','transport','recovery','research','trials','claims','fresh','batch'])
    fs.extend(run.ROOT/'v2bench'/p for p in research.EXTRA)
    fs.extend(run.ROOT/'v3mask'/p for p in ('__init__.py','policy.py','upstream.py'))
    return {**BASE_FILES(a),**{str(f.relative_to(run.ROOT)):run.sha(f) for f in fs}}


def ingredients(a):
    assets=research.encoder_files(a) if a.split=='bcp' else BASE_ING(a)
    mode,m=parse(a.method)
    fs=[]
    if 'sdk' in m:
        fs.append(run.BASE/'qwen_agent-0.0.27-py3-none-any.whl')
    if 'mask' in m:
        v3mask.load_kernel()
        fs.append(v3mask.KERNEL)
    if m.split('_')[-1] in ('gain','raser','raw','uncorrected','rule'):
        d=BASE/'paired'
        cfg=json.loads((d/'schema.json').read_text())
        assert cfg['policy_source']==run.sha(Path('v3lab/policy.py'))
        fs.extend([d/'schema.json']+[d/(k+'.txt') for k in cfg['names']])
        split=json.loads((SPLIT/'schema.json').read_text())
        assert split['source']==run.sha(Path('v3lab/router.py'))
        assert split['post_schema']==run.sha(d/'schema.json')
        fs.extend([SPLIT/'schema.json']+[SPLIT/(k+'.txt') for k in split['heads']])
    if a.split in PROBE:
        fs.extend([D/'docs.jsonl',D/'index.json'])
    for file in fs:
        assets[str(file.resolve().relative_to(run.ROOT.parent))]=run.sha(file)
    return assets


async def controller(m,x,c):
    mode,ctrl=parse(m)
    c.mode=mode
    if ctrl in ('v2','qwen','bounded_qwen','bounded_sdk'):
        return await BASE_SOLVE('fusion' if ctrl=='v2' else ctrl,x,c)
    r=Ledger(x,c)
    if ctrl.startswith('mask'):
        return await v3mask.run(r,readback=mode=='manual',keep=int(ctrl[4:]))
    style,route=ctrl.split('_')
    assert style in ('graph','one','fixed')
    single=style=='one'
    memory=mode=='auto' and style!='fixed'
    if route=='legacy':
        # Reuse the exact V2 risk gate and blind review on a matched terminal schema.
        f,_,_=await explore_only(r,memory=memory,single=single)
        return r.finish(await synthesis(r,f,True))
    f,draft,state=await prefix(r,memory=memory,single=single)
    feasible=actions(r,f)
    take,diag=decide(state,feasible,route=route,penalty=PENALTY)
    c.events.append(dict(kind='allocation',route=route,state=state,action=take,options=feasible,
                         penalty=PENALTY,adopt_margin=ADOPT_MARGIN,diagnostics=diag))
    final=draft
    adopted=False
    alt=''
    if take!='stop':
        outcome=await branch(r,f,draft,take,memory=memory,single=single)
        alt=outcome['proposal']
        adopted,post=accept(state,outcome,route=route,margin=ADOPT_MARGIN)
        if adopted:
            final=alt
        c.events.append(dict(kind='review_outcome',adopted=adopted,adoption_scores=post,**outcome))
    result=r.finish(final)
    result['details']=dict(mode=mode,style=style,route=route,action=take,adopted=adopted,
                           changed=norm(exact(final))!=norm(exact(draft)),
                           draft_present=bool(exact(draft)),visible=c.used_tokens)
    return result


async def explore_only(r,*,memory,single):
    from graph_research.graph.common import text_of,user
    from graph_research.graph.graph import PLAN,Frontier,query_pool
    from .search import step
    c=r.ctx
    plan=text_of(await c.ask('plan_queries',user(PLAN.format(n=c.left_search,question=r.question)),cap=192))
    f=Frontier(query_pool(r.question,plan),True)
    while c.left_search and c.left_out>=490 and c.left_in>=9500:
        if not await step(r,f,memory=memory,single=single) or f.stopping():
            break
    return f,None,None


def install():
    os.umask(0o077)
    aiohttp.ClientSession=single_use
    run.SEARCH.update(PROBE)
    run.SIZES.update(PROBE)
    run.DEV.update(PROBE)
    run.fingerprint=fingerprint
    run.ingredients=ingredients
    run.Search=Context
    run.datasets=datasets
    research.solve=controller
    v2search.solve=recovery.solve


def main():
    install()
    from graph_research.runtime.batch import freeze_files,plan,run_batch
    mode,name,*files=sys.argv[1:]
    assert name.startswith('v3_') or name=='dev'
    plans=[Path(f) for f in files]
    if mode=='freeze':
        assert name!='dev' and all(a.split=='bcp' for f in plans for a in plan(f,name))
        return freeze_files(plans,name)
    assert mode=='run'
    for path in plans:
        if name!='dev':
            cfg=json.loads((run.ROOT/'reports/gr2'/(name+'.json')).read_bytes())
            assert cfg['plans'][path.name]==path.read_text()
        else:
            assert all(a.split in PROBE for a in plan(path,name))
        run_batch(path,name)


if __name__=='__main__':
    main()
