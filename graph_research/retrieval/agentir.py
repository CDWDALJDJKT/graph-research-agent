"""Local adaptation of Tevatron/AgentIR-4B for an explicitly stated retrieval goal.

Follow texttron/AgentIR 9102796 and Tevatron/AgentIR-4B e31abb6.
Do not supply hidden model deliberation. All controllers in the shared-tool
condition use the user question as intent; a separate condition can forward
a verified parent span. Encoder, top-k, contents and full search budget are shared.
"""
import os
from collections import Counter
from functools import lru_cache
import json,hashlib,threading,os,time,argparse
from pathlib import Path
import numpy as np
from .dense import BASE, load_arrays
from .hybrid import serve, HybridHandler, identity
from .bm25_service import snippet
from .passages import Corpus,COUNT

DIRECTORY=BASE/'agentir'
PREFIX="Instruct: Given a user's reasoning followed by a web search query, retrieve relevant passages that answer the query while incorporating the user's reasoning\nQuery:"
INDEX_SHA=('c46bf3074b47847991ff67a7099d5272b4a715d6a229298ddd506db18eb69999',
           'a53a5c80bb703c1718dda107c6d911b637dfdd9cf71ec5feed8b8ecef8756ca7')

def inventory():
    lines=(DIRECTORY/'verified.sha256').read_text().splitlines()
    paths={name:sha for sha,name in (row.split('  ') for row in lines)}
    assert len(paths)==13 and sum(name.endswith('.safetensors') for name in paths)==2
    for name,sha in paths.items():
        dst=(DIRECTORY/name).resolve()
        if not dst.is_relative_to(DIRECTORY) or not dst.is_file():raise ValueError('bad name')
        if not name.endswith('.pkl') and identity(dst)!=sha:raise ValueError('checksum failed: '+name)
    return load_arrays([(DIRECTORY/'AgentIR_browsecomp-plus'/f'corpus.shard.{i}.pkl',s)
                        for i,s in enumerate(INDEX_SHA)],2560)

def rendered(query,intent):
    return PREFIX+'Reasoning: '+(intent.strip() or 'Empty')+'\n\nQuery: '+query

class Retriever:
    def __init__(self,device):
        import torch
        from transformers import AutoTokenizer,AutoModel
        self.device=device
        self.corpus=Corpus()
        self.a,self.ids=inventory()
        self.tk=AutoTokenizer.from_pretrained(DIRECTORY,padding_side='left',local_files_only=True)
        self.text_tk=AutoTokenizer.from_pretrained(BASE/'qwen_tokenizer',local_files_only=True)
        dtype=torch.float16 if device=='cuda' else torch.float32
        self.model=AutoModel.from_pretrained(DIRECTORY,local_files_only=True,trust_remote_code=False,
                         torch_dtype=dtype,use_safetensors=True).to(device).eval()
        self.lock=threading.Lock()
        self.sources={p:identity(Path(__file__).with_name(p)) for p in
                      ('agentir.py','dense.py','hybrid.py','passages.py','bm25_service.py')}
        self.info=dict(documents=COUNT,max_k=5,snippet_tokens=512,device=device,backend='agentir4-prefix',
            assets=identity(DIRECTORY/'verified.sha256'),sources=self.sources)
    @lru_cache(60000)
    def rank(self,q,intent):
        import torch
        with self.lock,torch.inference_mode():
            batch=self.tk([rendered(q,intent)],padding=True,truncation=True,max_length=8192,return_tensors='pt').to(self.device)
            h=self.model(**batch,use_cache=False).last_hidden_state[:,-1]
            vec=torch.nn.functional.normalize(h,p=2,dim=1).float().cpu().numpy()[0]
            # Exact FP32 dot over all supplied document vectors, not ANN.
            scores=self.a@vec
            top=np.argpartition(-scores,4)[:5]
            return [(self.ids[i],float(scores[i])) for i in sorted(top,key=lambda i:(-scores[i],i))]
    @lru_cache(30000)
    def window(self,i):
        return snippet(self.text_tk,self.corpus.get(i))
    def search(self,query,k,intent=''):
        if not isinstance(query,str) or not query.strip() or not isinstance(intent,str) or type(k)!=int or not 1<=k<=5:
            raise ValueError
        return [dict(docid=i,text=self.window(i),score=s) for i,s in self.rank(query,intent)[:k]]
    def close(self):
        self.corpus.close()

class Handler(HybridHandler):
    def do_POST(self):
        if self.path!='/search':return self.reply(404,{})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=1048576:return self.reply(413,{})
            msg=json.loads(self.rfile.read(size))
            if not isinstance(msg,dict) or 'intent' not in msg:raise ValueError
            result=self.server.engine.search(msg.get('query'),msg.get('k',5),msg['intent'])
        except (TypeError,ValueError,UnicodeError):
            return self.reply(400,{'error':'invalid request'})
        except Exception as exc:
            print('failed',type(exc).__name__,flush=True)
            return self.reply(503,{'error':'encoder failure'})
        self.reply(200,result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('verify','cpu','cuda','profile'))
    args=p.parse_args()
    if args.mode=='verify':
        a,b=inventory()
        print('verified',a.shape,len(set(b)),flush=True)
    elif args.mode=='profile':
        t=Retriever('cpu')
        for i in [1,4,12,2]:
            start=time.perf_counter()
            t.search('common document ranking measures',5,'How do researchers evaluate retrieval precision and recall? '*i)
            print(i,round(time.perf_counter()-start,4),flush=True)
        t.close()
    else:
        if args.mode=='cuda':
            assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
            import torch
            assert torch.cuda.mem_get_info()[0]>22*1024**3
        serve(Retriever(args.mode),18907,Handler)
