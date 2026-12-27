"""Action-specific benefit heads with a shared, cross-fitted acceptance gate.

The first pooled estimator never split on expand for either benefit head.
Separate models let additional retrieval and independent reading differ
without forcing a uniform direction of preference in each tree.
"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from functools import lru_cache
import numpy as np
from . import policy
from .policy import BASE,before,after,price,accept

SPLIT=BASE/'separate'


@lru_cache(None)
def experts():
    import lightgbm as lgb
    schema=json.loads((SPLIT/'schema.json').read_text())
    return schema,{key:lgb.Booster(model_file=str(SPLIT/(key+'.txt'))) for key in schema['heads']}


def decide(state,actions,route='gain',name='paired',penalty=.004,margin=0.):
    if route not in ('gain','uncorrected','raser','raw') or not state['valid'] or not actions:
        return policy.decide(state,actions,route,name,penalty,margin)
    schema,models=experts()
    assert sorted(state)==schema['features']
    x=np.array([[state[k] for k in schema['features']]],dtype=float)
    def predict(k):
        return float(models[k].predict(x,num_threads=1)[0])
    default=predict('start')
    scores={'stop':0.}
    diag={}
    for act in actions:
        p={kind:predict(act+'_'+kind) for kind in ('fix','harm','end','cost')}
        if route=='raser':
            val=p['end']-default
        elif route=='uncorrected':
            val=p['fix']
        else:
            val=p['fix']-p['harm']
        scores[act]=val-penalty*max(0,p['cost'])-margin
        diag[act]={**p,'start':default,'net':scores[act]}
    return max(scores,key=scores.get),diag


def fit():
    from .fit import fit_model,outcomes,hashed,PARAMS
    from .prepare import data
    if SPLIT.exists():
        raise FileExistsError(SPLIT)
    rows=sorted(outcomes('cftrain','fit'),key=lambda r:r['qid'])
    records=[]
    first=[]
    col=sorted(rows[0]['state'])
    for r in rows:
        if not r['state']['valid']:
            continue
        inp=[r['state'][k] for k in col]
        q0=float(np.mean(r['score']))
        first.append((inp,q0))
        for act,p in r['paths'].items():
            obs=after(r['state'],act,p['post'])
            post=sorted(obs)
            records.append((act,inp,[obs[k] for k in post],
                int(hashed('split:'+r['qid'])[:6],16)%4,q0,float(np.mean(p['score'])),price(p['cost']),
                bool(p['post']['valid'] and not p['post']['same'])))
    action,x,z,fold,q0,q1,cost,can=[np.asarray(part) for part in zip(*records)]
    diff=q1-q0
    fix=np.maximum(0.,diff)
    harm=np.maximum(0.,-diff)
    accepted=np.zeros(len(records),bool)
    for k in range(4):
        train=can&(fold!=k)
        test=can&(fold==k)
        preds=[fit_model(z[train],w[train],post).predict(z[test],num_threads=3) for w in (fix,harm)]
        accepted[test]=preds[0]>preds[1]
    original=json.loads((BASE/'paired/schema.json').read_text())
    assert int(accepted.sum())==original['oof_adopted'] and int(sum((diff>0)&accepted))==original['oof_fix']
    models={'start':fit_model(*zip(*first),col)}
    stats={}
    for act in policy.ACTIONS:
        ids=action==act
        for k,target in dict(fix=fix*accepted,harm=harm*accepted,cost=cost,end=q1).items():
            models[act+'_'+k]=fit_model(x[ids],target[ids],col,k=='cost')
        stats[act]=dict(n=int(ids.sum()),oof_fix=int(sum(ids&accepted&(diff>0))),
                        oof_harm=int(sum(ids&accepted&(diff<0))))
    SPLIT.mkdir(parents=True)
    for name,m in models.items():
        m.save_model(str(SPLIT/(name+'.txt')))
    schema=dict(stats=stats,heads=sorted(models),features=col,params=PARAMS,
                post_schema=data.sha(BASE/'paired/schema.json'),source=data.sha(Path(__file__)),
                train_sha=original['dataset'],created=time.time())
    (SPLIT/'schema.json').write_text(json.dumps(schema,indent=2))
    print('trained',stats)
    for route in ('gain','raser'):
        choices=Counter(decide(r['state'],list(r['paths']),route)[0] for r in rows)
        print(route,choices)


def replay(tag):
    from . import fit as fitting
    fitting.decide=decide
    rows=list(fitting.outcomes(tag,'valid'))
    variants=[('gain',p,m) for p in [0.,.004,.012] for m in [0.,.05]]
    variants+=[(s,.004,0.) for s in ['raser','stop','verify','search','confidence','raw','uncorrected']]
    res={}
    for group,data in [('all',rows),('hot',[r for r in rows if r['group']=='hot']),('multi',[r for r in rows if r['group']!='hot'])]:
        stats=[fitting.replay(data,s,'paired',p,m) for s,p,m in variants]
        res[group]=stats
        if group=='all':
            for row in stats:
                print(json.dumps(row))
    dst=Path('reports/gr3')/(tag+'_separate_replay.json')
    dst.write_text(json.dumps(dict(n=len(rows),source=tag,results=res),indent=2))


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='train':
        fit()
    elif sys.argv[1]=='replay':
        replay(sys.argv[2])
    else:
        raise ValueError
