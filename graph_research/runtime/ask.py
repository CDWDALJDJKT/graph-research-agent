"""Run the 4B primary policy on a single question without submitting or scoring it.

Use the local AgentIR service, or --corpus for a small JSONL collection with
one unique numeric docid and one text string per row. Output goes to stdout.
"""
import argparse,asyncio,json,os,re,sys,time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import aiohttp
from graph_research.anchors.inputs import terms
from graph_research.graph.common import citation_ids,exact
from . import recovery
from .runtime import DEADLINE,get_model

def collection(path,tok):
    docs=[]
    seen=set()
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():continue
            row=json.loads(line)
            k=str(row.get('docid',''))
            text=row.get('text')
            if (not re.fullmatch('[0-9]+',k) or k in seen or
                not isinstance(text,str) or not text.strip()):
                raise ValueError('Need distinct numeric docid and nonempty text')
            seen.add(k)
            ids=tok.encode(text,add_special_tokens=False)
            snippet=tok.decode(ids[:512],skip_special_tokens=True) if len(ids)>512 else text
            docs.append(dict(docid=k,text=snippet))
    if not docs:raise ValueError('Empty document collection')
    return docs,[Counter(terms(d['text'])) for d in docs]

async def ask(question,corpus=None):
    if time.time()>=DEADLINE:raise TimeoutError('Set GR2_STOP to the authorized end time before launch')
    a=SimpleNamespace(method='recover_fusion',model='q4',window=32768,ipt=65536,opt=6144,
                      searches=6,seed=42,split='adhoc',retriever=18907)
    tok=get_model(a.model)
    if not question.strip() or len(tok.encode(question,add_special_tokens=False))>2048:
        raise ValueError('Supply a question of 1 to 2048 tokens')
    docs=collection(corpus,tok) if corpus is not None else None
    item={'question':question,'qid':'adhoc'}
    start=time.monotonic()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True),
                                     timeout=aiohttp.ClientTimeout(total=600)) as session:
        ctx=recovery.budget(a,item,session,18901,docs)
        ctx.backend='agentir4-prefix' if docs is None else 'local-bm25-prefix'
        result=await recovery.solve(a.method,item,ctx)
    ids=set(result['retrieved_docids'])
    refs=citation_ids(result['pred'])
    nodes=[{k:e[k] for k in ('node','parents','added','quote_sources','stop')}
           for e in ctx.events if e['kind']=='search_node']
    assert len(nodes)==len(ctx.evidence)==a.searches-ctx.left_search
    for node,(q,_) in zip(nodes,ctx.evidence):node['query']=q
    return dict(status=result['status'],answer=exact(result['pred']),response=result['pred'],
                observed_citations=[k for k in refs if k in ids],
                unobserved_citations=[k for k in refs if k not in ids],retriever=ctx.backend,
                nodes=nodes,documents_seen=len(ids),input_tokens=a.ipt-ctx.left_in,
                output_tokens=a.opt-ctx.left_out,calls=ctx.requests,
                independent_review=any(e.get('role')=='independent_read' for e in ctx.events),
                seconds=round(time.monotonic()-start,3))

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',type=Path,help='Optional local JSONL passages instead of AgentIR')
    parser.add_argument('question',nargs='?',help='Reads stdin when omitted')
    args=parser.parse_args()
    query=(args.question if args.question is not None else sys.stdin.read()).strip()
    print(json.dumps(asyncio.run(ask(query,args.corpus)),ensure_ascii=False,indent=2))
