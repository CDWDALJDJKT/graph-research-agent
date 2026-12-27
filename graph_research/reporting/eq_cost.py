"""Post-hoc paired cost and fault diagnostics. No prompts, tool arguments or answers exported."""
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'private/gr3/eq/paired'
OUT=ROOT/'reports/gr3'


def summarize(env, report):
    rows=defaultdict(dict)
    counts=defaultdict(lambda:defaultdict(Counter))
    faults=defaultdict(Counter)
    for p in (EXP/env).glob('*.json.gz'):
        with gzip.open(p) as f:
            r=json.load(f)
        assert r['registration']==report['registration'] and r['environment']==env
        k=r['variant']
        q=r['id']
        assert k in ('official','v3') and q not in rows[k]
        for a in r['events']:
            counts[k][a['name']][a['status']]+=1
        if 'failure' in r:
            text=r['failure'].lower()
            kind=next((s for s in ('budget','timeout','connection','memory') if s in text),'other')
            faults[k][kind]+=1
        rows[k][q]=[r['elapsed_s'], len(r['events']), sum(e['seconds'] for e in r['events'])]
    assert rows['official'].keys()==rows['v3'].keys() and len(rows['official'])==120
    indices=np.random.default_rng(42).integers(120, size=(20000,120))
    fields={}
    for i,field in enumerate(('elapsed_seconds','tool_events','tool_seconds')):
        def arr(k):
            return np.array([rows[k][q][i] for q in sorted(rows[k])])
        a,b=arr('official'),arr('v3')
        if i<2:
            for k,v in [('official',a),('v3',b)]:
                assert abs(v.sum()-report['groups'][env+'-'+k][['seconds','events'][i]])<1e-6
        delta=(b-a)[indices].mean(1)
        rel=100*(b[indices].mean(1)/a[indices].mean(1)-1)
        ci=lambda x: np.percentile(x,[2.5,97.5]).tolist()
        fields[field]=dict(base=float(a.mean()),v3=float(b.mean()),delta_ci=ci(delta),
                         pct_change=100*(b.mean()/a.mean()-1),pct_change_ci=ci(rel))
    return dict(tool_counts=counts,exceptions=faults,cost=fields)


if __name__=='__main__':
    os.umask(0o077)
    src=json.loads((EXP/'score/report.json').read_text())
    report={env:summarize(env,src) for env in ('local','live')}
    for name,values in [('evidencequest',src),('eq_cost',report)]:
        (OUT/(name+'.json')).write_text(json.dumps(values,indent=2)+'\n')
