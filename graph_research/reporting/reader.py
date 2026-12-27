"""Count corrections and harm on sealed reading trajectories, grouped by action."""
from pathlib import Path
from collections import defaultdict, Counter
import json
import os


def decompose(tag):
    folder=Path('runs/gr2')/tag
    scores=json.loads((folder/'paired_gate.json').read_text())
    detail={r['id']:r for r in scores['rows']}
    gates=defaultdict(Counter)
    cost=Counter()
    for line in (folder/'pred.jsonl').open():
        p=json.loads(line)
        r=detail.pop(p['id'])
        d=p['details']
        s=gates[d['gate']]
        x=r['delta']['score']
        s.update(n=1,gain=int(x>0),loss=int(x<0),delta=x)
        cost.update(total=p['ipt']+p['opt'],questions=1)
    assert not detail
    for line in (folder/'trace.jsonl').open():
        for e in json.loads(line)['events']:
            if e.get('role')=='verify_source' and e['kind']=='llm':
                cost.update(extra=e['ipt']+e['opt'],calls=1)
    return dict(counts=gates,cost=cost,token_overhead=cost['extra']/(cost['total']-cost['extra']))


if __name__=='__main__':
    os.umask(0o077)
    data={tag:decompose('v3_read'+tag) for tag in ('hot','lb1','lb2')}
    (Path('reports/gr3')/'reading_actions.json').write_text(json.dumps(data,indent=2))
    # V2 comparison code uses a constant display title even for V3 runs.
    for tag in data:
        page=Path('reports/gr3')/('v3_read'+tag+'.md')
        if page.is_file():
            raw=page.read_text(encoding='utf8')
            if raw.startswith('# GraphResearch V2 · '):
                page.write_text(raw.replace('# GraphResearch V2 · ','# GraphResearch V3 · ',1),encoding='utf8')
