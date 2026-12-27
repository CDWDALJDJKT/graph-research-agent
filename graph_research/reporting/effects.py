"""Same-trace decomposition after the 36 submissions and 5 diagnostic replays.

Scores are never used to select a response. All contrasts keep the full denominator.
Multiple seeds on one question are one resampling cluster.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import os
import numpy as np
from graph_research.agent.stage import ROOT, ARCHIVE, OUTPUT, complete, registered
from graph_research.agent.audit import TARGETS
from graph_research.runtime.run import sha

BASE = ROOT / 'private/gr2/evals/qwen3-32b-bf16/gr2'


def read(path):
    return json.loads(path.read_bytes())


def measure(tag, ids):
    before = read(BASE/(tag+'_draft')/'answers/scores.json')
    after = read(BASE/tag/'answers/scores.json')
    assert sorted(before) == sorted(after) == ids and len(ids) == 830
    assert read(ARCHIVE/(tag+'_draft')/'projection.json')['sha256'] == sha(ARCHIVE/tag/'trace.jsonl')
    parts = defaultdict(Counter)
    rows = {}
    for raw in (ARCHIVE/tag/'trace.jsonl').open():
        data = json.loads(raw)
        q = data['id']
        assert q not in rows
        events = data['events']
        j, = [i for i,e in enumerate(events) if e['kind']=='allocation']
        a = events[j]
        b = int(before[q]['correct'])
        f = int(after[q]['correct'])
        review = [e for e in events if e['kind']=='review_outcome']
        assert len(review) == int(a['action']!='stop')
        valid = bool(a['state']['valid'])
        restore = any(e['kind']=='recovery' for e in events)
        assisted = valid and not restore and a['action']!='stop'
        branch = a['action'] if assisted else ('restore' if restore else ('invalid' if not valid else 'stop'))
        adopted = bool(review and review[0]['adopted'])
        different = bool(review and review[0]['post']['valid'] and not review[0]['post']['same'])
        extra = sum(e['ipt']+e['opt'] for e in events[j:] if e['kind']=='llm')
        billed = sum(e['ipt']+e['opt'] for e in events if e['kind']=='llm')
        assert billed>=extra>=0
        if assisted and not adopted:
            assert b==f
        if branch=='stop':
            assert b==f and not extra
        item = dict(n=1,initial=b,final=f,fix=int(f>b),harm=int(b>f),unjudged_initial=int(not before[q]['judged']),
                    reviewed=len(review),different=int(different),accepted=int(adopted),extra=extra,total=billed)
        for k in [branch,'all']:
            parts[k].update(item)
        effect=(f-b) if assisted else 0
        rows[q]=[b,f,effect,(f-b)-effect,extra,billed]
    assert sorted(rows)==ids
    mat=np.asarray([rows[q] for q in ids],dtype=float)
    return dict(parts=parts,extra_share=parts['all']['extra']/parts['all']['total']),mat


def effect(x):
    # Unit = percentage points on all 830 tasks. Exploratory intervals.
    d=100*x.mean(0)
    rng=np.random.default_rng(20261223)
    boot=np.concatenate([rng.choice(d,size=(200,830),replace=True).mean(1) for _ in range(100)])
    return dict(delta_pp=float(d.mean()),by_seed_pp=(100*x.mean(1)).tolist(),
                ci95_pp=np.percentile(boot,[2.5,97.5]).tolist())


def main():
    os.umask(0o077)
    specs=registered('v3_search')
    assert len(specs)==36
    for tag in specs:
        complete(tag)
    for tag in list(specs)+[s+'_draft' for s in TARGETS]:
        assert read(ROOT/'reports/gr2/bcp/qwen3-32b-bf16'/tag/'summary.json')['n']==830
    ids=sorted(specs[TARGETS[0]]['ids'])
    records={}
    stats={}
    for tag in TARGETS:
        stats[tag],records[tag]=measure(tag,ids)
    matrices={m:np.stack([records['v3_'+m+str(s)] for s in (42,43)]) for m in ('joint','shared')}
    comparisons={}
    for k,r in matrices.items():
        assert np.array_equal(r[:,:,1]-r[:,:,0],r[:,:,2]+r[:,:,3])
        comparisons[k]=dict(total_change=effect(r[:,:,1]-r[:,:,0]),review=effect(r[:,:,2]),
                            invalid_or_recovery=effect(r[:,:,3]),mean_extra_tokens=r[:,:,4].mean(),
                            token_share=r[:,:,4].sum()/r[:,:,5].sum())
    diff=matrices['joint']-matrices['shared']
    comparisons['joint_minus_shared']={k:effect(diff[:,:,j]) for j,k in
                                      enumerate(['initial','submitted','review','invalid_or_recovery'])}
    report=dict(n=830,replications=[42,43],scope='posthoc descriptive, invalid/recovery precedence; 20k question bootstrap',
                counts=stats,comparisons=comparisons)
    (OUTPUT/'effects.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
