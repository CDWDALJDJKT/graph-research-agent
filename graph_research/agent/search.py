"""State-only features and reachable, costed continuations for the search graph.

The draft is not a submission. Train-only data collection copies the exact
same prefix; production executes at most one branch before a single submission.
"""
from dataclasses import replace
import asyncio
import copy
import re
import time

from graph_research.graph.common import ANSWER, exact, norm, text_of, citation_ids, pack, user
from graph_research.graph.graph import (PLAN, READ, FORM, Step, Frontier, keys, query_pool,
                            render, risks, synthesis, EMPTY)
from .evidence import Ledger


def confidence(text):
    m=re.search(r'(?im)confidence\W*(\d+)', text)
    return min(int(m[1]),100)/100 if m else 0.


def answer_features(record,frontier,draft):
    ans=norm(exact(draft))
    has=bool(ans) and ans not in EMPTY-{'no'}
    cites=set(citation_ids(draft))
    sources={d for d,text in record.docs.items() if has and f' {ans} ' in f' {norm(text)} '}
    candidates=frontier.candidates()
    return dict(valid=int(bool(exact(draft))),concrete=int(has),confidence=confidence(draft),
                invalid_cite=int(bool(cites-set(record.docs))),cites=len(cites),
                verbatim=len(sources),supported=len(cites&sources),
                agree=len(candidates.get(ans,())),alternatives=len(set(candidates)-{ans}),
                done=int(any(norm(s.gap)=='done' and norm(s.candidate)==ans for s in frontier.steps)),
                risk=len(risks(record,frontier,draft)))


def features(record,frontier,draft):
    ctx=record.ctx
    steps=frontier.steps
    events=[e for e in ctx.events if e['kind']=='retrieval']
    gaps=[e['scores'][0]-e['scores'][-1] for e in events]
    last=events[-1]['scores']
    previously={d for s in steps[:-1] for d in s.docids}
    notes=frontier.notes()
    used={d for s in steps for d,_ in s.quotes}
    q=keys(record.question)
    overlap=set().union(*(keys(t) for t in notes))
    return dict(**answer_features(record,frontier,draft),
        mode=int(ctx.mode!='prefix'),turns=len(steps),pending=len(frontier.pending),
        freshness=len(set(steps[-1].docids)-previously)/5,
        unique=len(record.docs)/(5*len(steps)),quoted=len(used),notes=len(notes),
        q_coverage=len(q&overlap)/max(1,len(q)),q_length=len(q),
        unresolved=sum(norm(s.gap)!='done' for s in steps)/len(steps),
        last_done=int(norm(steps[-1].gap)=='done'),
        peak=max(e['scores'][0] for e in events),recent=last[0],margin=last[0]-last[1],
        spread=sum(gaps)/len(gaps),in_left=ctx.left_in/ctx.first_in,
        out_left=ctx.left_out/ctx.first_out,search_left=ctx.left_search)


def fork(record,frontier):
    # No session/tokenizer copies; both are immutable from the policy's perspective.
    ctx=copy.copy(record.ctx)
    ctx.lock=asyncio.Lock()
    for name in ['spans','texts','events','evidence','indices']:
        setattr(ctx,name,copy.deepcopy(getattr(ctx,name)))
    return (Ledger(record.item,ctx,copy.deepcopy(record.docs),copy.deepcopy(record.searches),
                   copy.deepcopy(record.ranks)),copy.deepcopy(frontier))


def mark(c):
    return (c.left_in,c.left_out,c.left_search,len(c.events))


def delta(c,start):
    i,o,n,p=start
    elapsed=sum(e.get('seconds',0.)+e.get('window_seconds',0.) for e in c.events[p:])
    return dict(ipt=i-c.left_in,opt=o-c.left_out,searches=n-c.left_search,seconds=round(elapsed,4))


async def step(record,f,*,memory=True,single=False):
    c=record.ctx
    parent,q=f.pop()
    if not q or c.left_search<=0:
        return False
    c.intent=record.question
    prior=''
    if parent is not None:
        prev=f.steps[parent]
        if prev.quotes:
            prior=prev.quotes[0][1]
        if memory and prior:
            c.intent=record.question+'\nSource text: '+prior
            if norm(prev.gap) not in EMPTY and keys(prev.gap)&keys(record.question+' '+prior):
                c.intent+='\nQuestion to check: '+prev.gap[:180]
    hits=await record.retrieve(q)
    docs={h['docid']:h['snippet'] for h in hits}
    cap=min(210,c.left_out-420)
    room=min(c.window-cap,c.left_in-min(6500,c.left_in//2))
    raw=''
    if docs and cap>=76 and room>720:
        header=f"Question: {record.question}\nSearch: {q}"
        if single and f.steps:
            header+='\nShared scratchpad:\n'+'\n'.join(f.notes()[-6:])
            header+='\nEarlier tentative answers: '+', '.join(f.candidates())
        elif prior:
            header+='\nPrior clue to check: '+prior
        # Include exactly the observations for this node. Avoid reading a different,
        # cached window in the ledger when checking the quote.
        rows=[f'[{d}] {text}' for d,text in docs.items()]
        raw=render(text_of(await c.ask('read_results',pack(c,header,rows,READ,room),cap=cap,schema=FORM)))
    s=Step.read(len(f.steps),parent,q,docs,raw,record.question)
    if c.mode!='prefix':
        verified=[]
        for doc,span in s.quotes:
            if any(' '+norm(span)+' ' in ' '+norm(text)+' ' for text in c.spans[doc].values()):
                record.record_span(doc,span)
                verified.append((doc,span))
        s=replace(s,quotes=tuple(verified))
    new=len(set(docs)-f.used)
    f.add(s)
    c.events.append(dict(kind='search_node',node=s.index,parents=[] if parent is None else [parent],
                         document_ids=s.docids,added=new,quote_sources=[d for d,_ in s.quotes],
                         candidate_sources=s.sources,open_gap=s.gap,next_query=s.next_query,stop=f.stopping()))
    return True


async def prefix(record,*,memory=True,single=False,cap=5,adaptive=True):
    c=record.ctx
    prompt=user(PLAN.format(n=c.left_search,question=record.question))
    plan=text_of(await c.ask('plan_queries',prompt,cap=192))
    f=Frontier(query_pool(record.question,plan),True)
    while c.left_search and len(f.steps)<cap and c.left_out>=490 and c.left_in>=9500:
        if not await step(record,f,memory=memory,single=single):
            break
        if adaptive and f.stopping():
            break
    if not f.steps:
        raise ValueError('zero search nodes')
    draft=await synthesis(record,f,False)
    return f,draft,features(record,f,draft)


def actions(record,frontier):
    c=record.ctx
    out=[]
    if c.left_in>1700 and c.left_out>=360:
        out.append('verify')
    if c.left_in>=9500 and c.left_out>=1100 and c.left_search and copy.deepcopy(frontier).pop()[1]:
        out.append('search')
    return out


async def branch(record,f,draft,action,*,memory=True,single=False):
    c=record.ctx
    start=mark(c)
    before=set(record.docs)
    if action=='search':
        if not await step(record,f,memory=memory,single=single):
            raise ValueError('unavailable expansion')
    elif action!='verify':
        raise ValueError(action)
    header='Question: '+record.question
    if single:
        header+='\nReview your provisional conclusion:\n'+draft
    pref=record.ordered()
    if action=='search':
        last=f.steps[-1]
        pref=record.ordered(prefer=[d for d,_ in last.quotes]+list(last.sources)+list(last.docids)[:2])
    msg=pack(c,header,record.rows(pref),
        'Check every constraint independently against the original sources. Distinguish the target '
        'from intermediate entities. Check dates, conflicting evidence and near matches.\n'+header.split('\nReview your provisional')[0]+'\n'+ANSWER,
        min(c.window-900,c.left_in-128,14800))
    candidate=text_of(await c.ask('independent_read',msg,cap=512))
    post=answer_features(record,f,candidate)
    post.update(same=int(norm(exact(draft))==norm(exact(candidate))),
                new=len(set(record.docs)-before),new_support=len((set(record.docs)-before)&set(citation_ids(candidate))),
                common_cites=len(set(citation_ids(candidate))&set(citation_ids(draft))))
    return dict(action=action,cost=delta(c,start),post=post,proposal=candidate)


async def collect(ctx,x,*,memory,single=False):
    assert ctx.args.split in ('fit','valid')
    record=Ledger(x,ctx)
    f,draft,state=await prefix(record,memory=memory,single=single)
    out=dict(qid=x['qid'],state=state,draft=draft,base_cost=delta(ctx,(ctx.first_in,ctx.first_out,ctx.args.searches,0)),
             paths={},single=single)
    for action in actions(record,f):
        r,g=fork(record,f)
        v=await branch(r,g,draft,action,memory=memory,single=single)
        out['paths'][action]={**v,'events':r.ctx.events[len(ctx.events):]}
    out['events']=ctx.events
    return out
