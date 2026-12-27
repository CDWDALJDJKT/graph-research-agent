"""Pre-action and post-observation gates. No training keys or gold outcomes at inference."""
from functools import lru_cache
from pathlib import Path
import json
import os
import numpy as np

BASE=Path('private/gr3/router')
ACTIONS=('verify','search')


def before(x,action):
    return {**x,'expand':int(action=='search')}


def after(x,action,post):
    return {**before(x,action),**{'next_'+k:v for k,v in post.items()},
            **{'diff_'+k:v-x[k] for k,v in post.items() if k in x}}


def price(cost):
    """One unit per 10k extra model tokens, or 30 seconds on the same host."""
    return .8*(cost['ipt']+cost['opt'])/10000+.2*min(4,cost['seconds']/30.0)


@lru_cache(None)
def load(name):
    import lightgbm as lgb
    path=BASE/name
    schema=json.loads((path/'schema.json').read_text())
    return schema,{k:lgb.Booster(model_file=str(path/(k+'.txt'))) for k in schema['names']}


def predict(models,kind,x,names,columns):
    assert set(x)==set(columns)
    values=np.array([[x[k] for k in columns]],dtype='float64')
    return {k:float(models[k].predict(values,num_threads=1)[0])
            for k in names if k.startswith(kind+'_')}


def decide(state,actions,route='gain',name='paired',penalty=.004,margin=0.):
    if not actions:
        return 'stop',{}
    if not state['valid']:
        return ('verify' if 'verify' in actions else actions[0]),{'missing':True}
    if route in ('stop','search','verify'):
        return (route if route in actions else 'stop'),{}
    if route=='rule':
        return ('verify' if state['risk'] and 'verify' in actions else 'stop'),{}
    if route=='confidence':
        return (actions[-1] if state['confidence']<.75 else 'stop'),{}
    spec,models=load(name)
    values={'stop':0.}
    diagnostics={}
    for act in actions:
        inp=before(state,act)
        p=predict(models,'pre',inp,spec['names'],spec['pre'])
        if route=='raser':
            value=p['pre_end']-p['pre_start']
        elif route=='uncorrected':
            value=p['pre_fix']
        elif route in ('gain','raw'):
            value=p['pre_fix']-p['pre_harm']
        else:
            raise ValueError(route)
        values[act]=value-penalty*max(0.,p['pre_cost'])-margin
        diagnostics[act]={**p,'net':values[act]}
    return max(values,key=values.get),diagnostics


def accept(state,result,route='gain',name='paired',margin=0.):
    post=result['post']
    if not post['valid'] or post['same']:
        return False,{}
    if not state['valid'] or route in ('raw','raser','confidence','search','verify'):
        return True,{}
    spec,models=load(name)
    p=predict(models,'post',after(state,result['action'],post),spec['names'],spec['post'])
    return p['post_fix']-p['post_harm']>margin,p
