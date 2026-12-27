"""Embed a separate train-only document collection with the public AgentIR-4B recipe.

Same normalized last-token encoder for raw passages and instruction-formatted
queries as https://huggingface.co/Tevatron/AgentIR-4B. No BCP vectors or labels.
"""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np

from graph_research.retrieval.agentir import DIRECTORY, rendered
from graph_research.agent.prepare import D, data, read_rows


def model():
    import torch
    from transformers import AutoTokenizer,AutoModel
    for row in (DIRECTORY/'verified.sha256').read_text().splitlines():
        h,n=row.split('  ')
        if not n.endswith('.pkl') and data.sha(DIRECTORY/n)!=h:
            raise ValueError(n)
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    assert torch.cuda.mem_get_info()[0]>22*1024**3
    tok=AutoTokenizer.from_pretrained(DIRECTORY,padding_side='left',local_files_only=True)
    net=AutoModel.from_pretrained(DIRECTORY,local_files_only=True,trust_remote_code=False,
                                torch_dtype=torch.float16,use_safetensors=True).to('cuda').eval()
    return tok,net


def encode(tok,net,texts):
    import torch
    batch=tok(texts,padding=True,truncation=True,max_length=2048,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        h=net(**batch,use_cache=False).last_hidden_state[:,-1]
        v=torch.nn.functional.normalize(h,p=2,dim=1).float().cpu().numpy()
    if not np.isfinite(v).all():
        raise ValueError('invalid embedding')
    return v


def build():
    os.umask(0o077)
    p=D/'docs.jsonl'
    assert data.sha(p)==json.loads((D/'manifest.json').read_text())['files']['docs']
    rows=[r['text'] for r in read_rows(p)]
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]))
    arr=np.zeros((len(rows),2560),np.float32)
    tok,net=model()
    start=time.monotonic()
    n=0
    while n<len(rows):
        c=24 if len(rows[order[n]])<1800 else 8
        ids=order[n:n+c]
        arr[ids]=encode(tok,net,[rows[j] for j in ids])
        n+=len(ids)
        if n%768==0 or n==len(rows):
            print(n,len(rows),round(time.monotonic()-start,2),flush=True)
    assert np.allclose(np.linalg.norm(arr,axis=1),1.,atol=0.003)
    np.save(D/'dev.new.npy',arr)
    (D/'dev.new.npy').replace(D/'dev.npy')
    (D/'index.json').write_text(json.dumps(dict(source=data.sha(p),vectors=data.sha(D/'dev.npy'),
                              encoder=data.sha(DIRECTORY/'verified.sha256'),shape=arr.shape)))
    print('READY',arr.shape,flush=True)


if __name__=='__main__':
    build()
