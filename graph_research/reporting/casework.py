"""Aggregate behavior at the registered 4B gate. Export no prompts, answers or IDs."""
import json,os
from collections import Counter, defaultdict
from hashlib import sha256
from .effects import BASE,read
from graph_research.agent.stage import ARCHIVE,OUTPUT,complete


def main():
    os.umask(0o077)
    cases=defaultdict(list)
    outcomes=defaultdict(Counter)
    for tag in ['v3_joint42','v3_joint43']:
        complete(tag)
        first=read(BASE/(tag+'_draft')/'answers/scores.json')
        last=read(BASE/tag/'answers/scores.json')
        assert first.keys()==last.keys() and len(first)==830
        seen=set()
        for row in map(json.loads,(ARCHIVE/tag/'trace.jsonl').open()):
            key=row['id']
            assert key not in seen
            seen.add(key)
            a=first[key]
            b=last[key]
            events=row['events']
            decision,=[e for e in events if e['kind']=='allocation']
            if not decision['state']['valid'] or any(e['kind']=='recovery' for e in events):
                continue
            action=decision['action']
            if action=='stop':
                continue
            e,=[e for e in events if e['kind']=='review_outcome']
            gain=int(b['correct'])-int(a['correct'])
            assert e['adopted'] or not gain
            state=decision['state']
            post=e['post']
            name='fix' if gain>0 else ('harm' if gain<0 else 'unchanged')
            spent=e['cost']['ipt']+e['cost']['opt']
            outcomes[action].update(n=1,adopt=int(e['adopted']),fix=int(gain>0),harm=int(gain<0),
                unchanged=int(not gain),extra_tokens=spent,new_documents=post['new'],
                higher_recall=int(b['recall']>a['recall']),lower_recall=int(b['recall']<a['recall']),
                better_recall_fix=int(b['recall']>a['recall'] and gain>0),
                better_recall_harm=int(b['recall']>a['recall'] and gain<0))
            if gain:
                fields=('confidence','cites','supported','agree','alternatives','risk')
                example=dict(seed=int(tag[-2:]),action=action,outcome=name,
                    trace_key=sha256((tag+'/'+key).encode()).hexdigest()[:16],
                    initial_turns=state['turns'],new_documents=post['new'],new_tokens=spent,
                    before={k:state[k] for k in fields},after={k:post[k] for k in fields},
                    recall=[a['recall'],b['recall']])
                cases[action+'_'+name].append(example)
    examples={k:min(v,key=lambda e:e['trace_key']) for k,v in cases.items()}
    out=dict(scope='descriptive; joint dual seed; review and search with valid draft, excluding recovery',
        selection='lowest SHA256(tag + slash + id) per action and outcome; no examples for static answers',
        outcomes=outcomes,examples=examples)
    (OUTPUT/'casework.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
