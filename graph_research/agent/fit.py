"""Offline training and development replay. Only labels from the public training splits."""
from pathlib import Path
from collections import Counter
import argparse
import json
import time
import os
import numpy as np
import lightgbm as lgb

from .policy import BASE, before, after, price, decide, accept
from .prepare import D, data, read_rows, hashed
from graph_research.runtime.multidev import answer_score
from graph_research.graph.common import exact

PARAMS=dict(num_leaves=7,min_data_in_leaf=45,min_data_in_bin=6,learning_rate=.055,
            lambda_l2=2.,seed=813,deterministic=True,force_col_wise=True,
            verbosity=-1,num_threads=3,feature_pre_filter=False)


def quality(answer,truth):
    pred=exact(answer)
    em,f1=answer_score(pred,truth['answers'])
    if truth['group']=='hot' and pred:
        from graph_research.assessment.gr_data import key
        if key(pred)!=key(truth['answers'][0]) and {key(pred),key(truth['answers'][0])}&{'yes','no','noanswer'}:
            f1=0.
    return np.array([em,f1],float)


def outcomes(tag,split):
    d=Path('runs/gr3')/tag
    manifest=json.loads((d/'manifest.json').read_text())
    assert manifest['config']['split']==split
    assert manifest['source_sha']==data.sha(D/(split+'.jsonl'))
    assert data.sha(D/'keys.jsonl')==json.loads((D/'manifest.json').read_text())['files']['keys']
    keys={r['qid']:r for r in read_rows(D/'keys.jsonl') if r['split']==split}
    assert len(keys)==len(manifest['ids']) and set(manifest['ids'])==set(keys)
    assert data.sha(d/'paired.jsonl')==json.loads((d/'done.json').read_text())['sha']
    for r in read_rows(d/'paired.jsonl'):
        truth=keys.pop(r['qid'])
        r.pop('events')
        for a,p in r['paths'].items():
            p.pop('events')
            p['score']=quality(p['proposal'],truth)
        r['score']=quality(r['draft'],truth)
        r['group']=truth['group']
        yield r
    assert not keys


def fit_model(values,target,columns,cost=False):
    x=np.asarray(values,dtype=float)
    y=np.asarray(target,dtype=float)
    obj='regression_l2' if cost else 'cross_entropy'
    return lgb.train({**PARAMS,'objective':obj},lgb.Dataset(x,label=y,feature_name=columns),
                     num_boost_round=48)


def train(tag,name):
    path=BASE/name
    if path.exists():
        raise FileExistsError(path)
    xs,ys,fold,weight=[],[],[],[]
    for r in sorted(outcomes(tag,'fit'),key=lambda x:x['qid']):
        for a,p in r['paths'].items():
            x=r['state']
            if not x['valid']:
                continue
            u=before(x,a)
            v=after(x,a,p['post'])
            pre=sorted(u)
            post=sorted(v)
            xs.append([u[k] for k in pre])
            ys.append([v[k] for k in post])
            fold.append(int(hashed('split:'+r['qid'])[:6],16)%4)
            q0=float(np.mean(r['score']))
            q1=float(np.mean(p['score']))
            eligible=int(p['post']['valid'] and not p['post']['same'])
            weight.append([q0,q1,price(p['cost']),eligible])
    x,y,fold=np.array(xs),np.array(ys),np.array(fold)
    q0,q1,cost,can=np.asarray(weight).T
    can=can.astype(bool)
    change=q1-q0
    fix=np.maximum(0.,change)
    harm=np.maximum(0.,-change)
    if np.sum(can)<100:
        raise ValueError('too few divergent proposals for adoption training')
    # Fold by question, keeping all continuation choices in the same fold.
    # An assigned path is labelled with the utility of its out-of-fold
    # adoption decision, never its in-sample prediction or the better answer.
    accepted=np.zeros(len(fold),bool)
    for k in range(4):
        train=can&(fold!=k)
        test=can&(fold==k)
        score=[fit_model(y[train],z[train],post).predict(y[test],num_threads=3) for z in (fix,harm)]
        accepted[test]=score[0]>score[1]
    models={}
    for key,z in [('post_fix',fix),('post_harm',harm)]:
        models[key]=fit_model(y[can],z[can],post)
    targets=dict(pre_fix=fix*accepted,pre_harm=harm*accepted,pre_start=q0,pre_end=q1,pre_cost=cost)
    for k,z in targets.items():
        models[k]=fit_model(x,z,pre,k=='pre_cost')
    path.mkdir(parents=True)
    for k,m in models.items():
        m.save_model(str(path/(k+'.txt')))
    report=dict(tag=tag,n=len(xs),diverged=int(sum(can)),oof_adopted=int(sum(accepted)),
        raw_fix=int(sum((change>0)&can)),raw_harm=int(sum((change<0)&can)),
        oof_fix=int(sum((change>0)&accepted)),oof_harm=int(sum((change<0)&accepted)),
        policy_source=data.sha(Path('v3lab/policy.py')),training_source=data.sha(Path(__file__)),
        dataset=data.sha(Path('runs/gr3')/tag/'paired.jsonl'),pre=pre,post=post,names=sorted(models),
        params=PARAMS,lightgbm=lgb.__version__,created=time.time())
    (path/'schema.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


def replay(rows,route,name,penalty,margin):
    vals=[]
    counts=Counter()
    for r in rows:
        x=r['state']
        a,_=decide(x,list(r['paths']),route,name,penalty)
        counts[a]+=1
        c=r['base_cost']
        tok=c['ipt']+c['opt']
        n=c['searches']
        score=r['score']
        if a!='stop':
            p=r['paths'][a]
            tok+=p['cost']['ipt']+p['cost']['opt']
            n+=p['cost']['searches']
            use,_=accept(x,p,route,name,margin)
            if use:
                counts['accepted']+=1
                score=p['score']
                counts['fixed']+=int(score[0]>r['score'][0])
                counts['harmed']+=int(score[0]<r['score'][0])
        vals.append([*score,tok,n])
    em,f1,tok,n=np.mean(vals,axis=0)
    return dict(route=route,penalty=penalty,margin=margin,em=round(100*em,3),
                f1=round(100*f1,3),tokens=round(tok,2),searches=round(n,3),counts=counts)


def evaluate(tag,name):
    rows=list(outcomes(tag,'valid'))
    variants=[(s,.004,0.) for s in ['stop','verify','search','confidence','raser','uncorrected','raw']]
    variants+=[('gain',p,m) for p in [0.,.004,.012] for m in [0.,.05]]
    records={}
    for split,items in [('all',rows),('hot',[r for r in rows if r['group']=='hot']),('multi',[r for r in rows if r['group']!='hot'])]:
        stats=[replay(items,r,name,p,m) for r,p,m in variants]
        records[split]=stats
        if split=='all':
            for s in stats:
                print(s,flush=True)
    output=Path('reports/gr3')/(tag+'_'+name+'_replay.json')
    output.write_text(json.dumps(dict(source=tag,n=len(rows),router=name,results=records),indent=2))


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('train','replay'))
    p.add_argument('tag')
    p.add_argument('--name',default='paired')
    args=p.parse_args()
    (train if args.mode=='train' else evaluate)(args.tag,args.name)
