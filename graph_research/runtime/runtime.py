"""Qwen chat templates, per-request admission, real token accounting and tool traces."""
import os
import asyncio, hashlib, json, os, re, time
from functools import lru_cache
from pathlib import Path
from graph_research.anchors.runtime import Context
from graph_research.anchors.inputs import ROOT, terms, ordering, bm25, Counter, digest

BASE=ROOT/'private/gr2'
MODELS={'q4':BASE/'models/q4','q9':BASE/'models/q9','old':ROOT.parent/'models/Qwen3-8B'}
DEADLINE=int(os.environ.get('GR2_STOP',1797947100))
@lru_cache(None)
def get_model(model):
    from transformers import PreTrainedTokenizerFast
    d=MODELS[model]
    cfg=json.loads((d/'tokenizer_config.json').read_text())
    tmpl=(d/'chat_template.jinja').read_text() if (d/'chat_template.jinja').exists() else cfg['chat_template']
    return PreTrainedTokenizerFast(tokenizer_file=str(d/'tokenizer.json'),chat_template=tmpl,
                                 eos_token='<|im_end|>',pad_token='<|endoftext|>')

def untrusted(text):
    return re.sub(r'<\|[A-Za-z0-9_]+?\|>', ' ', text or '')

def normalize(messages):
    out=[]
    for m in messages:
        msg={**m,'content':untrusted(m.get('content'))}
        if m.get('tool_calls'):
            calls=[]
            for call in m['tool_calls']:
                fn=dict(call['function'])
                if isinstance(fn['arguments'],str):
                    fn['arguments']=json.loads(fn['arguments'])
                calls.append(dict(call,function=fn))
            msg['tool_calls']=calls
        out.append(msg)
    return out

def answer(body,thinking):
    # Never publish or grade unfinished reasoning as an answer.
    if '</think>' in body:return body.rsplit('</think>',1)[1].strip()
    return '' if thinking else body.strip()

def tool_message(raw):
    calls=[]
    for name,body in re.findall(r'<function=([^>\n]+)>(.*?)</function>',raw,re.S):
        args={k.strip():v.strip() for k,v in re.findall(r'<parameter=([^>\n]+)>(.*?)</parameter>',body,re.S)}
        if args:
            calls.append({'type':'function','id':f'call_{len(calls)}','function':{
                'name':name.strip(),'arguments':json.dumps(args,ensure_ascii=False)}})
    if calls:return dict(role='assistant',content=raw.split('<tool_call>')[0].strip(),tool_calls=calls)
    return dict(role='assistant',content=raw)

class Budget:
    def configure(self,a,session,port):
        self.args=a
        self.session=session
        self.port=port
        self.window=a.window
        self.first_in=self.left_in=a.ipt
        self.first_out=self.left_out=a.opt
        self.left_search=a.searches
        self.model=a.model
        self.tok=get_model(self.model)
        self.seed=a.seed
        self.events=[]
        self.lock=asyncio.Lock()
        self.requests=0

    def _ids(self,messages,tools,thinking):
        rendered=self.tok.apply_chat_template(normalize(messages),tools=tools,add_generation_prompt=True,
                                              tokenize=False,enable_thinking=thinking)
        return self.tok.backend_tokenizer.encode(rendered,add_special_tokens=False).ids
    def count(self,value,tools=None):
        if isinstance(value,str):return len(self.tok.backend_tokenizer.encode(value,add_special_tokens=False).ids)
        return len(self._ids(value,tools,False))
    def trim(self,text,limit):
        if limit<=0:return ''
        if len(text)<limit//4:return text
        ids=self.tok.backend_tokenizer.encode(text,add_special_tokens=False).ids
        if len(ids)<=limit:return text
        def d(x):return self.tok.backend_tokenizer.decode(x,skip_special_tokens=False)
        if limit<12:return d(ids[:limit])
        k=limit//2-4
        return d(ids[:k])+'\n[...]\n'+d(ids[-k:])

    async def _post(self,port,endpoint,payload):
        for trial in range(3):
            if time.time()>=DEADLINE:raise TimeoutError('time cap')
            try:
                async with self.session.post(f'http://127.0.0.1:{port}/{endpoint}',json=payload) as res:
                    if res.status!=200:raise RuntimeError(f'HTTP {res.status}: '+(await res.text())[:95])
                    return await res.json()
            except Exception as exc:
                if trial==2 or 'HTTP 4' in str(exc):raise
                self.events.append(dict(kind='retry_transport',endpoint=endpoint,why=type(exc).__name__))
                await asyncio.sleep(3+trial*5)
    async def llm(self,role,messages,cap,tools=None,thinking=False,temperature=0.,top_p=1.,schema=None):
        async with self.lock:
            limit=min(cap,self.left_out)
            room=min(self.left_in,self.window-limit)
            if room<80 or limit<1:
                self.events.append(dict(kind='budget',role=role))
                return ''
            ids=self._ids(messages,tools,thinking)
            cut=max(0,len(ids)-room)
            if cut:
                ids=ids[:room//2]+ids[-(room-room//2):]
            self.left_in-=len(ids)
            self.left_out-=limit
            call=self.requests
            self.requests+=1
        payload=dict(model=self.model,prompt=ids,add_special_tokens=False,max_tokens=limit,
                     temperature=temperature,top_p=top_p,seed=self.seed+call if temperature else self.seed,
                     stop=['<|im_end|>','<|endoftext|>'],skip_special_tokens=False)
        if temperature:payload['top_k']=20
        if schema:payload['structured_outputs']={'json':schema}
        t=time.monotonic()
        r=await self._post(self.port,'v1/completions',payload)
        opt=r['usage']['completion_tokens']
        ipt=r['usage']['prompt_tokens']
        if ipt!=len(ids) or opt>limit:raise ValueError(('usage mismatch',ipt,len(ids),opt,limit))
        self.left_out+=limit-opt
        choice=r['choices'][0]
        raw=choice['text'].removesuffix('<|im_end|>').removesuffix('<|endoftext|>')
        result=answer(raw,thinking)
        self.events.append(dict(kind='llm',role=role,seq=call,source=digest(str(ids))[:16],ipt=ipt,opt=opt,
                     cap=limit,cut=cut,think=thinking,temperature=temperature,top_p=top_p,structured=bool(schema),
                     reason=choice['finish_reason'],seconds=round(time.monotonic()-t,4),output=result,
                     unclosed=thinking and '</think>' not in raw))
        return result

class Reader(Budget,Context):
    def __init__(self,a,x,session,port):
        self.tok=get_model(a.model)
        # Frozen V1 chunking and precomputed rank features for ALL model comparisons.
        Context.__init__(self,x,a.split,session,port,indexed=a.method not in ('direct','native'),
                         window=a.window,seed=a.seed)
        self.configure(a,session,port)
    async def ask(self,role,prompt,cap=256,*,thinking=False,temperature=0.,top_p=1.):
        return await self.llm(role,[dict(role='user',content=prompt)],cap,
                              thinking=thinking,temperature=temperature,top_p=top_p)

class Search(Budget):
    def __init__(self,a,x,session,port,dev=None):
        self.configure(a,session,port)
        self.item=x
        self.question=x['question']
        self.dev=dev
        self.index_seconds=0
        self.backend='official-bm25' if dev is None else ('musique-train-bm25' if a.split=='multidev' else 'hotpot-train-bm25')
        self.indices=[]
    async def ask(self,role,messages,cap=256,*,tools=None,thinking=False,temperature=0.,top_p=1.,schema=None):
        raw=await self.llm(role,messages,cap,tools,thinking,temperature,top_p,schema)
        return tool_message(raw) if tools else dict(role='assistant',content=raw)
    async def search(self,query,k=5):
        if not isinstance(query,str) or not query.strip() or k<1 or k>5:raise ValueError('invalid search')
        if self.left_search<=0:
            self.events.append(dict(kind='budget',role='search'))
            return []
        self.left_search-=1
        t=time.monotonic()
        if self.dev is not None:
            docs,counters=self.dev
            result=[docs[i] for i in ordering(bm25(counters,query))[:k]]
        else:
            result=await self._post(self.args.retriever,'search',dict(query=query,k=k))
        assert isinstance(result,list) and len(result)<=k
        self.events.append(dict(kind='retrieval',query=query,docids=[str(d['docid']) for d in result],
                                seconds=round(time.monotonic()-t,5)))
        return result

def train_documents(items):
    """Tool access to existing, unlabelled HotpotQA train passages, only for development."""
    docs={}
    for x in items:
        for title,sents in x['docs']:
            text=title+'\n'+''.join(sents)
            docs[digest(text)[:12]]=dict(docid=str(int(digest(text)[:12],16)),text=text)
    docs=list(docs.values())
    return docs,[Counter(terms(x['text'])) for x in docs]
