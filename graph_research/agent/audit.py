"""Decompose deployed decisions using the sealed draft before evaluation.

The diagnostic folder contains the raw structured draft submitted to the same
scorer, without any extra model calls or altered guesses. It cannot participate
in selection, training, or answer replacement.
"""
from collections import Counter
from pathlib import Path
import json,sys,os,time
from .stage import registered,complete,ARCHIVE,OUTPUT,ROOT
from graph_research.runtime.run import dump,sha
from graph_research.runtime.claims import canonical
from graph_research.graph.common import exact,norm

TARGETS=['v3_joint42','v3_joint43','v3_shared42','v3_shared43','v3_fixed42']


def project(tag):
    src=ARCHIVE/tag
    dst=ARCHIVE/(tag+'_draft')
    answers=dst/'answers'
    answers.mkdir(parents=True,exist_ok=True)
    items={json.loads(s)['id']:json.loads(s) for s in (src/'pred.jsonl').open()}
    trace={}
    for line in (src/'trace.jsonl').open():
        row=json.loads(line)
        assert row['id'] not in trace
        trace[row['id']]=row['events']
    assert trace.keys()==items.keys()
    counts=Counter()
    for key in sorted(trace):
        events=trace[key]
        j,= [i for i,e in enumerate(events) if e['kind']=='allocation']
        drafts=[e for e in events[:j] if e['kind']=='llm' and e['role']=='synthesize']
        assert len(drafts)==1
        d=drafts[0]
        text=d.get('emitted','')
        if text:
            assert d['reason']=='stop' and text==canonical(d['output'])
        hits=[e for e in events[:j] if e['kind']=='retrieval']
        retrieved=sorted({doc for e in hits for doc in e['docids']})
        result=dict(query_id=key,pred=text,status='completed' if text else 'incomplete',
                   tool_call_counts=dict(search=len(hits)),retrieved_docids=retrieved,
                   result=[dict(type='output_text',output=text)] if text else [])
        counts[events[j]['action']]+=1
        counts['text_change']+=int(text!=items[key]['pred'])
        if events[j]['action']=='stop' and text:
            assert text==items[key]['pred']
        path=answers/(key+'.json')
        if path.exists():
            assert json.loads(path.read_text())==result
        else:
            path.write_text(dump(result))
    assert len(list(answers.glob('*.json')))==830
    note=dict(scope='diagnostic_only',source=tag,sha256=sha(src/'trace.jsonl'),n=len(trace),counts=counts)
    (dst/'projection.json').write_text(dump(note))
    # The queue requires a completion marker for any supplied answer collection.
    # No wall-time or serving statistic is attributed to these replays.
    (dst/'time.jsonl').write_text(dump(dict(diagnostic_only=True,projected=time.time(),original=tag))+'\n')
    print(tag,dict(counts),flush=True)


def score(tag):
    path=ROOT/'private/gr2/evals/qwen3-32b-bf16/gr2'
    def load(n):
        raw=json.loads((path/n/'answers/scores.json').read_text())
        return {key:bool(r['correct']) for key,r in raw.items()}
    before=load(tag+'_draft')
    after=load(tag)
    assert before.keys()==after.keys() and len(after)==830
    groups={}
    for line in (ARCHIVE/tag/'trace.jsonl').open():
        row=json.loads(line)
        key=row['id']
        a,=[e for e in row['events'] if e['kind']=='allocation']
        reviews=[e for e in row['events'] if e['kind']=='review_outcome']
        recovered=any(e['kind']=='recovery' for e in row['events'])
        gate='recovery' if recovered else ('no_draft' if not a['state']['valid'] else a['action'])
        r=groups.setdefault(gate,Counter())
        r['n']+=1
        r['first']+=before[key]
        r['final']+=after[key]
        r['fix']+=int(not before[key] and after[key])
        r['harm']+=int(before[key] and not after[key])
        if reviews:
            r['adopt']+=int(reviews[0]['adopted'])
        if gate=='stop':
            assert before[key]==after[key]
    return dict(n=len(after),draft=sum(before.values()),submitted=sum(after.values()),groups=groups)


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='project':
        for candidate in registered('v3_search'):
            complete(candidate)
        for name in TARGETS:
            project(name)
    elif sys.argv[1]=='score':
        r={tag:score(tag) for tag in TARGETS}
        (OUTPUT/'decisions.json').write_text(json.dumps(r,indent=2))
        print(json.dumps(r))
    else:
        raise ValueError
