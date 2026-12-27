"""Local CPU retrieval over the official Tevatron BrowseComp-Plus Qwen index.
The same corpus and document ids are required for all agent variants.
"""
import hashlib, pickle, sqlite3
from pathlib import Path
import numpy as np
from .passages import BASE, DB, COUNT

MODEL=BASE.parents[2]/'models/Qwen3-Embedding-0.6B'
INDEX=BASE/'indexes/qwen3-embedding-0.6b'
PROMPT="Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
# Tevatron/browsecomp-plus-indexes b3f37f70c33829eb09d04784a54277a31871fd63
SHA=[
    'dcbe89464488f5dd03c70be5d580c3359a5a71795bf1011cdfe8dfe8567d572c',
    '8ee02040dd54deee6d3280c66dcd14429ec21833cc51196fe1d2f67dfdc4a4df',
    'bc89d5d90e8bdf127a194db6e1a352e26ca9c7a882d1da8feebbe19271c9c796',
    '6638bed8f88f4d8286af05d3c4bb232c83c2e869d1908bd400047889fe9b34bf'
]
WEIGHT='0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd'

class ArraysOnly(pickle.Unpickler):
    def find_class(self,module,name):
        if module=='numpy' and name in {'dtype','ndarray'}:return getattr(np,name)
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name=='_reconstruct':
            from numpy.core.multiarray import _reconstruct
            return _reconstruct
        raise pickle.UnpicklingError('unsupported array payload')

def load_arrays(files,dimension):
    vecs=np.empty((COUNT,dimension),dtype=np.float32)
    ids=[]
    for path,digest in files:
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest: raise ValueError('failed pinned SHA256')
            f.seek(0)
            a,b=ArraysOnly(f).load()
            if f.read(1):raise ValueError('trailing data')
        if type(a)!=np.ndarray or a.dtype not in (np.float32,np.float16) or a.shape!=(len(b),dimension):
            raise ValueError('wrong dimension or dtype')
        if not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a.astype('f'),axis=1),1.,atol=.02):
            raise ValueError('invalid embeddings')
        vecs[len(ids):len(ids)+len(b)]=a
        ids.extend(str(i) for i in b)
    db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        if len(ids)!=COUNT or set(ids)!={i for i, in db.execute('SELECT docid FROM docs')}:
            raise ValueError('cross-index mismatch')
    finally:
        db.close()
    return vecs,ids

class Dense:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.a,self.ids=load_arrays([(INDEX/f'corpus.shard{i}_of_4.pkl',s) for i,s in enumerate(SHA,1)],1024)
        with (MODEL/'model.safetensors').open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=WEIGHT:raise ValueError('weight mismatch')
        self.tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side='left')
        self.model=AutoModel.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float32,
                            use_safetensors=True,trust_remote_code=False).cpu().eval()

    def encode(self,queries):
        import torch
        inputs=self.tok([PROMPT+q for q in queries],padding=True,truncation=True,max_length=8192,return_tensors='pt')
        with torch.inference_mode():
            reps=self.model(**inputs,use_cache=False).last_hidden_state[:,-1]
            return torch.nn.functional.normalize(reps,p=2,dim=1).numpy()
    def search(self,queries,k=30):
        scores=self.encode(queries)@self.a.T
        hits=[]
        for row in scores:
            order=np.argpartition(-row,k-1)[:k]
            hits.append([self.ids[i] for i in sorted(order,key=lambda i:(-row[i],i))])
        return hits

if __name__=='__main__':
    import time
    d=Dense()
    print('index',d.a.shape,'ids',len(set(d.ids)),flush=True)
    for n in (1,1,4,6,1):
        start=time.perf_counter()
        r=d.search(['history and applications of semantic information retrieval '+str(i) for i in range(n)])
        print(n,round(time.perf_counter()-start,3),'seconds',len(r[0]),flush=True)
