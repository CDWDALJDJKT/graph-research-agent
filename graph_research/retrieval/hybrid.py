"""Secondary retrieval tool shared by both sides of an experiment.

Lucene and Qwen3 are fused by reciprocal rank. Every returned string contains
only extractive spans. Candidate ids outside the returned five are not exposed
to an agent or counted as retrieved for evaluation. No test labels or qrels.
"""
import argparse, functools, hashlib, json, math, re, signal, threading, time
from collections import Counter
from http.server import ThreadingHTTPServer
from .bm25_service import Handler
from .dense import Dense, BASE
from .passages import Corpus, COUNT

STOP=set("they she him these those with when into above after which about where under what because from who during this something answer have were had when was that for are the and can has not how other more will when would also his her one than but them all while two any also their been such should your some its only may over there does before between first about among person company question find both that asked whose known could provide called time many city around when did".split())

def terms(s):
    return [w for w in re.findall(r'[^\W_]+',s.casefold()) if (len(w)>2 or w.isdecimal()) and w not in STOP]

def focus(tk, text, query):
    """Title plus a window around the local maximum of IDF-weighted query coverage."""
    enc=tk.backend_tokenizer.encode(text,add_special_tokens=False)
    if len(enc.ids)<=512:return text
    offsets=enc.offsets
    fragments=[text[offsets[i][0]:offsets[min(len(offsets)-1,i+79)][1]] for i in range(0,len(offsets),80)]
    target=set(terms(query))
    seen=[target.intersection(terms(x)) for x in fragments]
    df=Counter(t for block in seen for t in block)
    weights={t:math.log(1+(len(seen)+1)/n) for t,n in df.items()}
    def value(j):
        block=seen[j:j+5]
        union=set().union(*block)
        return math.fsum(weights[t] for t in sorted(union))+.2*sum(len(x) for x in block)
    j=max(range(len(seen)-4),key=value)
    if j==0:return text[:offsets[511][1]]
    start,end=offsets[80*j][0],offsets[min(len(offsets)-1,80*(j+5)-1)][1]
    if start<offsets[75][1]:return text[:offsets[510][1]]
    return text[:offsets[74][1]]+'\n[...]\n'+text[start:end]

def merge(sparse,dense):
    # Equal RRF weights. Dense rank is the first deterministic tie breaker.
    scores=Counter()
    for seq in [dense,sparse]:
        for i,doc in enumerate(seq,1):
            scores[doc]+=1./(12+i)
    return scores.most_common()

def identity(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()

class Engine:
    def __init__(self,extract='focus'):
        from transformers import AutoTokenizer
        self.dense=Dense()
        self.corpus=Corpus()
        self.tokenizer=AutoTokenizer.from_pretrained(BASE/'qwen_tokenizer',local_files_only=True)
        self.extract=extract
        self.mutex=threading.Lock()
        self.sources={f:identity(BASE.parents[1]/'v2bench'/f) for f in
                       ('dense.py','hybrid.py','passages.py','Passages.java','bm25_service.py')}
        self.info=dict(documents=COUNT,max_k=5,snippet_tokens=512,candidates=30,rrf_k=12,
                       backend='qwen06-bm25-'+extract,sources=self.sources)
    @functools.lru_cache(7200)
    def ranking(self,q):
        with self.mutex:
            dense=self.dense.search([q])[0]
        sparse=[x['docid'] for x in self.corpus.search(q,30)]
        return merge(sparse,dense)
    @functools.lru_cache(20000)
    def text(self,docid,query):
        tk=self.tokenizer
        raw=self.corpus.get(docid)
        val=focus(tk,raw,query) if self.extract=='focus' else raw
        ids=tk.backend_tokenizer.encode(val,add_special_tokens=False).ids
        if len(ids)>512:val=tk.backend_tokenizer.decode(ids[:512],skip_special_tokens=True)
        return val
    def search(self,query,k):
        if not isinstance(query,str) or not query.strip() or type(k)!=int or not 1<=k<=5:raise ValueError
        return [dict(docid=i,score=s,text=self.text(i,query)) for i,s in self.ranking(query)[:k]]
    def close(self):self.corpus.close()

class HybridHandler(Handler):
    def do_GET(self):
        if self.path!='/health':return self.reply(404,{})
        return self.reply(200,self.server.engine.info)

def serve(engine,port,handler=HybridHandler):
    def stop(*a):raise SystemExit(0)
    signal.signal(signal.SIGTERM,stop)
    with ThreadingHTTPServer(('127.0.0.1',port),handler) as server:
        server.engine=engine
        try:
            assert len(engine.search('information retrieval',5))==5
            print('READY',port,json.dumps(engine.info),flush=True)
            server.serve_forever()
        finally:engine.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--port',default=18906,type=int)
    p.add_argument('--extract',choices=['prefix','focus'],default='focus')
    a=p.parse_args()
    serve(Engine(a.extract),a.port)
