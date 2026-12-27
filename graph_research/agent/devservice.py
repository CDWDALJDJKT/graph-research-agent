"""Serve ONLY pooled training documents on a separate local port."""
import json
import threading
from functools import lru_cache
import numpy as np
from graph_research.retrieval.agentir import Handler,serve,rendered,DIRECTORY
from graph_research.retrieval.bm25_service import snippet
from .index import encode,model
from .prepare import D,data,read_rows


class TrainOnly:
    def __init__(self):
        from transformers import AutoTokenizer
        info=json.loads((D/'index.json').read_text())
        assert info['source']==data.sha(D/'docs.jsonl')
        assert info['vectors']==data.sha(D/'dev.npy')
        assert info['encoder']==data.sha(DIRECTORY/'verified.sha256')
        self.a=np.load(D/'dev.npy',allow_pickle=False)
        self.docs=list(read_rows(D/'docs.jsonl'))
        assert len(self.docs)==len(self.a)
        self.tok,self.net=model()
        self.text=AutoTokenizer.from_pretrained('private/gr2/qwen_tokenizer',local_files_only=True)
        self.lock=threading.Lock()
        self.info=dict(backend='agentir4-train',documents=len(self.docs),**info)

    @lru_cache(maxsize=30000)
    def result(self,q,intent):
        with self.lock:
            vec=encode(self.tok,self.net,[rendered(q,intent)])[0]
            scores=self.a@vec
        top=np.argpartition(-scores,4)[:5]
        return [dict(docid=self.docs[i]['docid'],text=snippet(self.text,self.docs[i]['text']),
                     score=float(scores[i])) for i in sorted(top,key=lambda j:(-scores[j],j))]

    def search(self,query,k,intent=''):
        if not isinstance(query,str) or not query.strip() or not 1<=k<=5:
            raise ValueError
        return self.result(query,intent)[:k]

    def close(self):
        pass


if __name__=='__main__':
    serve(TrainOnly(),18908,Handler)
