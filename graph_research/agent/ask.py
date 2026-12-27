"""Answer one question with local 4B services. No grading, task ID or benchmark submission."""
import argparse
import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace

import aiohttp
from graph_research.runtime.runtime import DEADLINE, get_model
from graph_research.graph.common import citation_ids, exact
from . import run
from .profiles import SEARCH as PROFILES, DEFAULT_SEARCH


def describe(ctx, result):
    seen = set(result['retrieved_docids'])
    cited = citation_ids(result['pred'])
    nodes = []
    windows = {}
    quotes = []
    for event in ctx.events:
        kind = event['kind']
        if kind == 'source_span':
            key = (event['docid'],event['start'],event['end'])
            windows[key] = {k:event[k] for k in ('docid','version','start','end','char_start','char_end')}
        elif kind == 'verified_quote':
            key = (event['docid'],event['start'],event['end'])
            quotes.append({**windows[key], 'quote':event['quote']})
        elif kind == 'search_node':
            nodes.append({k:event[k] for k in ('node','parents','added','quote_sources','stop')})
    assert len(nodes) == len(ctx.evidence) == ctx.args.searches - ctx.left_search
    for node,(query,_) in zip(nodes,ctx.evidence):
        node['query'] = query
    calls = [e['role'] for e in ctx.events if e['kind']=='llm']
    return dict(status=result['status'],answer=exact(result['pred']),response=result['pred'],
                cited_seen=[d for d in cited if d in seen],cited_unseen=[d for d in cited if d not in seen],
                inspected_windows=[v for v in windows.values() if v['docid'] in cited],
                matched_reader_quotes=quotes,nodes=nodes,documents_seen=len(seen),
                input_tokens=ctx.first_in-ctx.left_in,output_tokens=ctx.first_out-ctx.left_out,
                calls=ctx.requests,independent_review='independent_read' in calls,
                arbitration='resolve_conflict' in calls,recovery='finalize_incomplete' in calls,
                allocation=next((e['action'] for e in ctx.events if e['kind']=='allocation'),None))


async def _ask(question, profile):
    if time.time()>=DEADLINE:
        raise TimeoutError('Set GR2_STOP to the authorized end time before launch')
    if not question.strip() or len(get_model('q4').encode(question,add_special_tokens=False))>2048:
        raise ValueError('Supply a question of 1 to 2048 tokens')
    args=SimpleNamespace(method=PROFILES[profile],model='q4',window=32768,ipt=65536,opt=6144,
                         searches=6,seed=42,split='adhoc',retriever=18907)
    x=dict(question=question,qid='adhoc')
    start=time.monotonic()
    async with run.single_use(timeout=aiohttp.ClientTimeout(total=600)) as session:
        ctx=run.Context(args,x,session,18901)
        result=await run.recovery.solve(args.method,x,ctx)
    return dict(profile=profile,method=args.method,seconds=round(time.monotonic()-start,3),
                **describe(ctx,result))


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--profile',choices=PROFILES,default=DEFAULT_SEARCH)
    cli.add_argument('question',nargs='?',help='Read stdin when omitted')
    args=cli.parse_args()
    q=(sys.stdin.read() if args.question is None else args.question).strip()
    run.install()
    print(json.dumps(asyncio.run(_ask(q,args.profile)),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
