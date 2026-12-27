"""Restore omitted proof steps using literal spans, without the ability to change an answer."""
import re
from .inputs import terms
from .evidence import norm, contains, alias

def supplement(x,sp,answer):
    docs=dict(x['docs'])
    names=list(dict.fromkeys(t for t,j in sp))
    if len(names)!=2: return sp
    facts={t:[norm(z) for z in docs[t]] for t in names}
    selected=[s for t,j in sp for s in [facts[t][j]]]
    titles=[alias(t) for t in names]
    q=norm(x['question'])
    entities=set(terms(q))-set(terms(' '.join(titles)))
    ans=norm(answer)
    demands=[]
    # Require literal support for a named answer not already attributed to a title.
    if ans and ans not in {'yes','no'} and not any(contains(z,ans) for z in selected+titles):
        demands.append((ans,names))
    # A bridge occurring in exactly one of the two articles must not go uncited.
    for t,other in zip(names,titles[::-1]):
        if len(other)>3 and not contains(q,other) and not any(a==t and contains(facts[t][j],other) for a,j in sp):
            demands.append((other,[t]))
    out=sp[:]
    for target,articles in demands:
        candidates=[]
        for t in articles:
            for j,z in enumerate(facts[t]):
                if contains(z,target):
                    candidates.append((len(set(terms(z))&entities),-j,t))
        if candidates:
            _,neg,t=max(candidates)
            if [t,-neg] not in out:
                out.append([t,-neg])
    return out
