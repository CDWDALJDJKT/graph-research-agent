"""Blind inputs and private keys for new HotpotQA/MuSiQue train-only decisions."""
import collections
import json
import os
import hashlib
from pathlib import Path

from graph_research.assessment import gr_data as data, gr_longdev as longdata
from graph_research.runtime.multidev import TRAIN, read_rows, publish, hashed

BASE = Path('private/gr3')
D = BASE / 'development'
SALT = 'gr3-states-v1:'
TARGET = dict(hot=1344, m2=448, m3=448, m4=448)


def prepare():
    os.umask(0o077)
    if (D/'manifest.json').exists():
        raise FileExistsError('Refusing to overwrite registered development data')
    files = ['train0.parquet','train1.parquet']
    for p in files:
        assert data.sha(data.RAW/p) == data.SOURCES[p][1]
    assert data.sha(TRAIN) == longdata.SOURCES[TRAIN.name][1]
    sources = [data.DATA / (p+'.jsonl') for p in ['hot','lb1','lb2','dev','longdev','mcdev','wikidev']]
    sources += [Path('private/gr2/multidev.jsonl'),Path('private/gr2/bcp/public.jsonl'),
                BASE/'horizon/exclude.jsonl']
    blocked = set()
    words = []
    inverted = collections.defaultdict(list)
    def remember(q, i):
        blocked.add(i)
        tok = set(data.key(q).split())
        for w in tok:
            inverted[w].append(len(words))
        words.append(tok)
    for p in sources:
        for x in read_rows(p):
            remember(x['question'],x.get('id',x.get('qid')))
    def eligible(q, i):
        if i in blocked:
            return False
        tok = set(data.key(q).split())
        if not tok:
            return False
        # Jaccard >= .80 requires overlap in the first floor(.20*n)+1
        # rarest tokens of the candidate. Recheck all hits exactly.
        ids = set()
        for w in sorted(tok,key=lambda k:(len(inverted[k]),k))[:len(tok)//5+1]:
            ids.update(inverted[w])
        for j in ids:
            s = words[j]
            if 5*len(s) >= 4*len(tok) and 4*len(s) <= 5*len(tok) and 5*len(s&tok) >= 4*len(s|tok):
                return False
        return True
    pool = []
    for x in data.hot_rows(files,['id','question']):
        pool.append(('hot',x['id'],x['question']))
    for x in read_rows(TRAIN):
        pool.append(('m'+x['id'][0],x['id'],x['question']))
    selected = {}
    counts = collections.Counter()
    skips = collections.Counter()
    for group,i,q in sorted(pool, key=lambda y:hashed(SALT+y[1])):
        if counts[group] >= TARGET[group]:
            continue
        if not eligible(q,i):
            skips[group]+=1
            continue
        remember(q,i)
        split='valid' if counts[group] % 7 == 0 else 'fit'
        selected[i]=dict(group=group,split=split,qid=hashed(SALT+i)[:24],question=q)
        counts[group]+=1
    assert dict(counts)==TARGET
    labels, docs = {}, {}
    def save(i,answers,paragraphs):
        supporting=set()
        for text,support in paragraphs:
            doc=str(int(hashed(text)[:12],16))
            assert docs.setdefault(doc,text)==text
            if support:
                supporting.add(doc)
        assert supporting and answers[0].strip()
        labels[i]=dict(source_id=i,answers=list(dict.fromkeys(answers)),supporting=sorted(supporting),
                       **{k:v for k,v in selected[i].items() if k!='question'})
    for r in data.hot_rows(files):
        if r['id'] in selected:
            x,y=data.hot_item(r)
            titles={t for t,_ in y['supporting_facts']}
            save(r['id'],[y['answer']],[(t+'\n'+''.join(d),t in titles) for t,d in x['docs']])
    for r in read_rows(TRAIN):
        if r['id'] in selected:
            assert r['answerable']
            save(r['id'],[r['answer'],*r['answer_aliases']],[(p['title']+'\n'+p['paragraph_text'],p['is_supporting']) for p in r['paragraphs']])
    assert len(labels)==len(selected)==len({x['qid'] for x in selected.values()})
    hashes={}
    for split in ['fit','valid']:
        # Independent answer file. No task type or source hint in public inputs.
        xs=[dict(qid=x['qid'],question=x['question']) for x in selected.values() if x['split']==split]
        hashes[split]=publish(D/(split+'.jsonl'),xs,True)
    hashes['keys']=publish(D/'keys.jsonl',[labels[i] for i in selected],True)
    hashes['docs']=publish(D/'docs.jsonl',[dict(docid=d,text=docs[d]) for d in sorted(docs)],True)
    note=dict(salt=SALT,counts=counts,skip=skips,docs=len(docs),n=len(selected),files=hashes,
              excluded={str(p):data.sha(p) for p in sources},source_sha={str(p):data.sha(p) for p in [TRAIN]+[data.RAW/n for n in files]})
    publish(D/'manifest.json',note,False)
    print(json.dumps(note,ensure_ascii=False),flush=True)


if __name__=='__main__':
    prepare()
