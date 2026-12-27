"""No label access. All offsets are into the supplied context, never an answer file."""
import re
import math
import json
import hashlib
from pathlib import Path
from collections import Counter
from functools import lru_cache
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "private/graphdata"
CACHE = ROOT / "private/index"
TOKENIZER = ROOT.parent / "models/Qwen3-8B/tokenizer.json"

@lru_cache(1)
def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))

def encode(text):
    return tokenizer().encode(text, add_special_tokens=False).ids

def decode(ids):
    return tokenizer().decode(ids, skip_special_tokens=False)

def trim(text, n):
    if n < 1:
        return ""
    if len(text) < n // 3:
        return text
    ids = encode(text)
    if len(ids) <= n:
        return text
    if n < 10:
        return decode(ids[:n])
    return decode(ids[:n//2-3]) + "\n[...]\n" + decode(ids[-(n//2-3):])

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def read(split):
    allowed={'id','question','context','choices','task','domain','docs'}
    with (DATA / (split + '.jsonl')).open() as f:
        for line in f:
            x=json.loads(line)
            if not x.get('id') or not x['question'] or 'answer' in x:
                raise ValueError('Invalid or labelled input')
            yield {k:v for k,v in x.items() if k in allowed}

STOP=set("the is or of in in by it a an from its at on this to that their his her was be and you which what who are as for when did do have has were with how where would about can does use than there will one these had".split())
def terms(text):
    return [w for w in re.findall(r'\w+',text.lower()) if w not in STOP and len(w)>1]

def bm25(rows, query):
    words=list(dict.fromkeys(terms(query)))
    n=len(rows)
    avg=sum(sum(r.values()) for r in rows)/max(1,n)
    idf={w:math.log((n+1)/(0.5+sum(w in r for r in rows))) for w in words}
    out=[]
    for row in rows:
        k=1.2*(0.25+0.75*sum(row.values())/max(1,avg))
        out.append(sum(idf[w]*(2.2*row[w])/(row[w]+k) for w in words if w in row))
    return out

def ordering(scores):
    return sorted(range(len(scores)),key=lambda i:-float(scores[i]))

def question(x):
    q=x['question'].strip()
    if x.get('choices'):
        q+='\n'+'\n'.join(f'({chr(65+i)}) {a}' for i,a in enumerate(x['choices']))
    return q

def instruction(x):
    if x.get('choices'):
        return 'Select one of the four options. Reply exactly "The correct answer is (X)" using A, B, C or D for X.'
    if x['task']=='hotpot':
        return ('Give an exact short answer (entity, number, yes or no). Cite only sentences required to prove the answer, '
                'including the bridge in another article. Use article:sentence ids as printed. Output exactly two lines:\n'
                'Answer: <short answer>\nSources: <id>, <id>')
    if x['task']=='qasper':
        return ('Answer very concisely. For yes/no questions give "yes" or "no". If the answer is not in the paper, '
                'give "unanswerable". Output only the answer, no explanation.')
    if x['task']=='narrativeqa':
        return 'Answer the story question as concisely as possible, a few words or a short phrase. Output only the answer.'
    return 'Return only the shortest exact answer to the question, with no explanation, citations or extra text.'

def chunks_for(x, size=3400):
    if x.get('docs'):
        return ['Article %d: %s\n'%(i,title)+'\n'.join('[%d:%d] %s'%(i,j,s.strip()) for j,s in enumerate(sentences))
                for i,(title,sentences) in enumerate(x['docs'])]
    # Bound tokenizer working memory even for million-word inputs.
    raw=x['context']
    out=[]
    stash=[]
    for a in range(0,len(raw),80000):
        ids=stash+encode(raw[a:a+80000])
        pos=0
        while len(ids)-pos>=size:
            stop=pos+size
            end=decode(ids[stop-180:stop])
            boundary=end.rfind('\n')
            if boundary<0:
                boundary=end.rfind('. ')
            if boundary>=0:
                stop-=min(180,len(encode(end[boundary+1:])))
            while stop>pos+size-210 and decode(ids[stop-3:stop]).endswith('\ufffd'):
                stop-=1
            out.append(decode(ids[pos:stop]))
            pos=stop
        stash=ids[pos:]
    if stash:
        out.append(decode(stash))
    return out or ['']

def resolve_refs(documents,text):
    refs=[]
    for i,j in re.findall(r'(?<!\d)(\d{1,2})\s*:\s*(\d{1,3})(?!\d)',text):
        i,j=int(i),int(j)
        if i<len(documents) and j<len(documents[i][1]):
            pair=[documents[i][0],j]
            if pair not in refs:
                refs.append(pair)
    return refs

def parse(x,raw):
    raw=raw.strip()
    if x.get('choices'):
        return {'pred':raw}
    if x.get('docs'):
        parts=re.split(r'(?i)\b(?:sources?|evidence|supporting facts?)\s*:',raw,maxsplit=1)
        head=parts[0].strip()
        match=re.search(r'(?im)^\s*(?:final )?answer\s*:\s*(.+)$',head)
        pred=match[1] if match else next(iter(head.splitlines()),'')
        return {'pred':pred.strip().strip('*"'),'sp':resolve_refs(x['docs'],parts[1] if len(parts)>1 else raw)}
    pred=next(iter(raw.splitlines()),'')
    return {'pred':re.sub(r'(?i)^(?:final )?answer\s*:\s*','',pred).strip().strip('"')}

def local_key(split,x):
    return CACHE/split/(digest(x['id'])[:32]+'.npz')

