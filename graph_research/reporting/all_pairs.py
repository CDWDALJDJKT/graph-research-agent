"""Explore every pair of dual-seed controls, retaining the registered primary test."""
from itertools import combinations
from types import SimpleNamespace
import json
import os
from .paired import ROOT, sealed, check_match, paired, read

D=ROOT/'reports/gr3'


def main():
    os.umask(0o077)
    main=read(D/'primary.json')
    assert main['seeds']==[42,43] and len(main['groups'])==8
    args=SimpleNamespace(allow_input_gap=False,allow_tool_gap=False,seed=20261218,bootstrap=10000,
                         permutations=50000)
    # Keep this order fixed; positive contrasts favor the left method.
    names=['legacy','raser','joint','shared','native','sdk','mask5','mask2']
    groups={m:[sealed(t,'qwen3-32b-bf16') for t in main['groups'][m]['tags']] for m in names}
    for runs in groups.values():
        assert [r['config']['seed'] for r in runs]==[42,43]
        for r in runs:
            check_match(groups['joint'][0],r,args)
    pairs={a+'-'+b:paired(groups[a],groups[b],args) for a,b in combinations(names,2)}
    floor=0.
    for j,item in enumerate(sorted(pairs.values(),key=lambda x:x['p'])):
        floor=min(1.,max(floor,(len(pairs)-j)*item['p']))
        item['p_holm_all_pairs']=floor
    rep=dict(scope='post-hoc family of all 28 primary pairs, left minus right',n=830,
             seeds=[42,43],stats=vars(args),pairs=pairs)
    (D/'all_pairs.json').write_text(json.dumps(rep,indent=2)+'\n')


if __name__=='__main__':
    main()
