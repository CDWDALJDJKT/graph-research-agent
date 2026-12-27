"""Post-hoc decomposition of the two pre-existing review comparators.

Only already sealed 'synthesize' emissions are allowed. No new agent calls.
This has a separate namespace and never participates in official submissions.
"""
import json, os, sys, time
from collections import Counter, defaultdict
import numpy as np
from graph_research.agent.stage import registered, complete, ARCHIVE, OUTPUT, ROOT
from graph_research.runtime.claims import canonical
from graph_research.runtime.run import dump, sha
from .effects import effect, read, BASE

TAGS = ['v3_'+name+str(s) for name in ('legacy','raser') for s in (42,43)]
SUFFIX = '_initial_posthoc'


def initial(row):
    events=row['events']
    j,=[i for i,e in enumerate(events) if e.get('kind')=='llm' and e.get('role')=='synthesize']
    d=events[j]
    text=d.get('emitted','')
    if text:
        assert d['reason']=='stop' and text==canonical(d['output'])
    hits=[e for e in events[:j] if e['kind']=='retrieval']
    retrieved=sorted({doc for e in hits for doc in e['docids']})
    result=dict(query_id=row['id'],pred=text,status='completed' if text else 'incomplete',
                tool_call_counts=dict(search=len(hits)),retrieved_docids=retrieved,
                result=[dict(type='output_text',output=text)] if text else [])
    return result,events[j+1:]


def project(tag):
    src=ARCHIVE/tag
    dst=ARCHIVE/(tag+SUFFIX)
    out=dst/'answers'
    out.mkdir(parents=True,exist_ok=True)
    seen=set()
    for row in map(json.loads,(src/'trace.jsonl').open()):
        q=row['id']
        assert q not in seen
        seen.add(q)
        result,_=initial(row)
        path=out/(q+'.json')
        if path.exists():
            assert read(path)==result
        else:
            path.write_text(dump(result))
    assert seen==set(read(src/'manifest.json')['ids']) and len(list(out.glob('*.json')))==830
    note=dict(scope='posthoc_only',source=tag,sha256=sha(src/'trace.jsonl'),n=len(seen))
    (dst/'projection.json').write_text(dump(note))
    (dst/'time.jsonl').write_text(dump(dict(diagnostic_only=True,projected=time.time(),original=tag))+'\n')
    print(tag,'diagnostic only',len(seen))


def measure(tag,ids):
    before=read(BASE/(tag+SUFFIX)/'answers/scores.json')
    after=read(BASE/tag/'answers/scores.json')
    assert sorted(before)==sorted(after)==ids
    src=ARCHIVE/tag
    assert read(ARCHIVE/(tag+SUFFIX)/'projection.json')['sha256']==sha(src/'trace.jsonl')
    parts=defaultdict(Counter)
    rows={}
    for row in map(json.loads,(src/'trace.jsonl').open()):
        q=row['id']
        result,events=initial(row)
        assert result==read(ARCHIVE/(tag+SUFFIX)/'answers'/(q+'.json'))
        a,b=int(before[q]['correct']),int(after[q]['correct'])
        review=any(e.get('role')=='independent_read' for e in events)
        arbitrate=any(e.get('role')=='resolve_conflict' for e in events)
        recovery=any(e['kind']=='recovery' for e in events)
        missing=not before[q]['judged']
        group=('recovery' if recovery else 'missing' if missing else 'arbitration'
               if arbitrate else 'review' if review else 'stop')
        if group=='stop':
            assert a==b
        extra=sum(e['ipt']+e['opt'] for e in events if e['kind']=='llm')
        billed=sum(e['ipt']+e['opt'] for e in row['events'] if e['kind']=='llm')
        for k in [group,'all']:
            parts[k].update(n=1,first=a,submitted=b,fix=int(b>a),harm=int(b<a),review=int(review),
                            arbitrate=int(arbitrate),extra=extra,billed=billed)
        d=(b-a) if group in ('arbitration','review') else 0
        rows[q]=[b-a,d,b-a-d,extra,billed]
    assert sorted(rows)==ids and len(rows)==830
    return parts,np.asarray([rows[q] for q in ids],dtype=float)


def main(op):
    os.umask(0o077)
    specs=registered('v3_search')
    assert len(specs)==36
    for t in specs:
        complete(t)
    if op=='project':
        for tag in TAGS:
            project(tag)
        return
    assert op=='report'
    out=dict(scope='exploratory only, 830 paired question clusters, both seeds, 20k bootstrap, no policy selection',
             by_tag={},comparisons={})
    for name in ('legacy','raser'):
        mats=[]
        for s in (42,43):
            tag='v3_'+name+str(s)
            parts,mat=measure(tag,sorted(specs[TAGS[0]]['ids']))
            out['by_tag'][tag]=parts
            mats.append(mat)
        r=np.stack(mats)
        out['comparisons'][name]=dict(total=effect(r[:,:,0]),review=effect(r[:,:,1]),
                                      empty_or_recovery=effect(r[:,:,2]),
                                      extra_token_share=r[:,:,3].sum()/r[:,:,4].sum())
    (OUTPUT/'review_posthoc.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
