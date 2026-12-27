"""A bounded, source-addressable observation ledger, shared by all controllers."""
from functools import lru_cache
import hashlib
import time
from pathlib import Path

from graph_research.runtime import reserve
from graph_research.retrieval.passages import Corpus
from graph_research.graph.common import Run,norm
from graph_research.graph.graph import keys
from .prepare import D,read_rows


@lru_cache(None)
def store(dev):
    if dev:
        texts={r['docid']:r['text'] for r in read_rows(D/'docs.jsonl')}
        return texts.__getitem__
    return Corpus().get


@lru_cache(None)
def tool_tokens():
    from tokenizers import Tokenizer
    return Tokenizer.from_file('private/gr2/qwen_tokenizer/tokenizer.json')


@lru_cache(maxsize=2048)
def tokens(dev,doc):
    raw=store(dev)(doc)
    enc=tool_tokens().encode(raw,add_special_tokens=False)
    return enc.ids,hashlib.sha256(raw.encode('utf8')).hexdigest(),enc.offsets


def decode(ids):
    return tool_tokens().decode(ids,skip_special_tokens=True)


class Search(reserve.Bound):
    """Charge previews, reads and actual model traffic independently.

    Full text is private to the deterministic local tool. The only observations
    a policy receives are the slices bought with the current search allowance.
    """
    def __init__(self,a,x,session,port,dev=None):
        super().__init__(a,x,session,port)
        self.train=a.split in ('fit','valid')
        if a.retriever!=(18908 if self.train else 18907):
            raise ValueError('wrong search service')
        self.backend='agentir4-train' if self.train else 'agentir4-prefix'
        self.mode='prefix'
        self.intent=''
        self.evidence=[]
        self.spans={}
        self.texts={}
        self.remaining=0
        self.used_tokens=0

    def view(self,doc,lo,limit,kind):
        ids,sha,offsets=tokens(self.train,doc)
        hi=min(lo+limit,len(ids))
        if hi<=lo:
            return None
        text=decode(ids[lo:hi])
        event=dict(kind='source_span',docid=doc,version=sha,start=lo,end=hi,
                   char_start=offsets[lo][0],char_end=offsets[hi-1][1],action=kind,
                   turn=self.args.searches-self.left_search)
        self.events.append(event)
        self.used_tokens+=hi-lo
        assert self.used_tokens<=2560*(self.args.searches-self.left_search)
        spans=self.spans.setdefault(doc,{})
        spans[(lo,hi)]=text
        # Keep previously acquired windows available, suppress contained text.
        self.texts[doc]='\n[…]\n'.join(t for (a,b),t in sorted(spans.items())
            if not any(c<=a and b<=d and (a,b)!=(c,d) for c,d in spans))
        return dict(docid=doc,snippet=text,start=lo,end=hi)

    def locate(self,doc,focus):
        # Lexical keyword match within a visible result's source. Never rank
        # documents outside the observed top-five union.
        ids,_,_=tokens(self.train,doc)
        width=960
        base=min(128,len(ids))
        if len(ids)<=base:
            return None
        targets=keys(focus)
        recent=keys(self.question)
        seen=self.spans[doc]
        last=max(base,len(ids)-width)
        best=None
        for lo in sorted(set(range(base,last+1,480))|{last}):
            hi=min(len(ids),lo+width)
            if any(a<=lo and b>=hi for a,b in seen):
                continue
            overlap=max((max(0,min(hi,b)-max(lo,a)) for a,b in seen),default=0)
            if overlap>width*.75:
                continue
            kw=keys(decode(ids[lo:hi]))
            score=(len(kw&targets)/max(len(targets),1)+.5*len(kw&recent)/max(len(recent),1)
                   -.15*overlap/width)
            val=(score,-lo)
            if best is None or val>best:
                best=val
        return None if best is None else -best[1]

    def open(self,doc,focus):
        if self.remaining<=0 or doc not in self.spans:
            return None
        self.remaining-=1
        start=time.monotonic()
        loc=self.locate(doc,focus)
        result=None if loc is None else self.view(doc,loc,960,'read')
        self.events.append(dict(kind='read_window',docid=doc,focus=focus[:320],
                                hit=result is not None,seconds=time.monotonic()-start))
        return result

    async def search(self,query,k=5):
        if not isinstance(query,str) or not query.strip() or k!=5 or self.left_search<=0:
            raise ValueError('out of bounds search')
        self.left_search-=1
        start=time.monotonic()
        intent=self.intent or self.question
        hits=await self._post(self.args.retriever,'search',dict(query=query,k=k,intent=intent))
        assert len(hits)==k
        docs=[str(h['docid']) for h in hits]
        assert len(set(docs))==k
        self.events.append(dict(kind='retrieval',query=query,docids=docs,intent=intent,
                          scores=[r['score'] for r in hits],seconds=round(time.monotonic()-start,5)))
        self.remaining=0
        if self.mode!='prefix':
            t=time.monotonic()
            self.remaining=2
            for doc,r in zip(docs,hits):
                r['text']=self.view(doc,0,128,'preview')['snippet']
            if self.mode=='auto':
                # All policies with auto tools use the same deterministic
                # routing rule, including SDK/native agents.
                focus=keys(query)
                def value(i):
                    preview=keys(hits[i]['text'])
                    return len(preview&focus)/max(1,len(focus))+.85/(i+1)
                for i in sorted(range(5),key=lambda j:-value(j)):
                    d=docs[i]
                    if self.remaining<1:
                        break
                    if len(tokens(self.train,d)[0])<=128:
                        continue
                    window=self.open(d,query)
                    if window:
                        hits[i]['text']+='\n[…]\n'+window['snippet']
            self.events.append(dict(kind='tool_spend',visible_tokens=self.used_tokens,
                                    window_seconds=time.monotonic()-t))
        else:
            self.used_tokens+=sum(len(tool_tokens().encode(r['text'],add_special_tokens=False).ids) for r in hits)
            self.texts.update({str(r['docid']):r['text'] for r in hits})
        self.evidence.append((query,hits))
        return hits


class Ledger(Run):
    @property
    def remaining_windows(self):
        return self.ctx.remaining

    async def open_window(self,docid,focus):
        doc=str(docid)
        if doc not in self.docs:
            return None
        item=self.ctx.open(doc,focus)
        if item:
            self.docs[doc]=self.ctx.texts[doc]
        return item

    async def retrieve(self,query):
        hits=await super().retrieve(query)
        if self.ctx.mode!='prefix':
            self.docs.update(self.ctx.texts)
        return hits

    def record_span(self,doc,quote):
        if self.ctx.mode=='prefix':
            return
        for (lo,hi),text in self.ctx.spans[doc].items():
            if ' '+norm(quote)+' ' in ' '+norm(text)+' ':
                self.ctx.events.append(dict(kind='verified_quote',docid=doc,start=lo,end=hi,quote=quote))
                return
        raise ValueError('unverified cross-window quote')
