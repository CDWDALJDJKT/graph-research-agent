"""Optional resumable HTTP range transfer of the three big index files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, json, time, requests, shutil
from graph_research.retrieval.download_bm25 import ROOT,REPO,REV,check,fetch

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--concurrent',type=int,default=6)
    ap.add_argument('--origin',default='https://huggingface.co')
    ap.add_argument('--size',type=int,default=1048576)
    args=ap.parse_args()
    files=json.loads((ROOT/'bm25.files.json').read_bytes())
    jobs=[]
    parts={}
    d=ROOT/'segments'
    d.mkdir(exist_ok=True)
    for f in sorted(files,key=lambda v:v['size']):
        dest=ROOT/f['path']
        if check(dest,f):continue
        if f['size']<=args.size:
            fetch(f)
            continue
        parts[dest]=[]
        for off in range(0,f['size'],args.size):
            end=min(f['size']-1,off+args.size-1)
            p=d/(dest.name+'.%012d-%012d'%(off,end))
            parts[dest].append(p)
            if p.exists() and p.stat().st_size==end-off+1:continue
            jobs.append((f,off,end,p))
    def transfer(job):
        f,off,end,p=job
        url=args.origin+'/datasets/'+REPO+'/resolve/'+REV+'/'+f['path']
        left=off
        tmp=p.with_name(p.name+'.part')
        for attempt in range(14):
            left=off+(tmp.stat().st_size if tmp.exists() else 0)
            if left==end+1:
                tmp.replace(p)
                return
            h={'Range':f'bytes={left}-{end}'}
            try:
                with requests.get(url,headers=h,stream=True,timeout=(30,90)) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f"bytes {left}-{end}/{f['size']}":raise ValueError('invalid range')
                    with tmp.open('ab') as out:
                        for data in r.iter_content(32768):
                            out.write(data)
                    if tmp.stat().st_size!=end+1-off:raise ValueError('unfinished')
                    tmp.replace(p)
                    return
            except Exception as e:
                print(p.name,left,type(e).__name__,getattr(getattr(e,'response',None),'status_code',''),flush=True)
                time.sleep(min(40,2*(attempt+1)))
        raise RuntimeError(p.name)
    print('pending',len(jobs),flush=True)
    start=time.monotonic()
    with ThreadPoolExecutor(args.concurrent) as ex:
        for i,_ in enumerate(ex.map(transfer,jobs)):
            if i%10==0:print('done',i+1,'of',len(jobs),round(time.monotonic()-start,1),flush=True)
    for f in files:
        dest=ROOT/f['path']
        if dest not in parts:continue
        tmp=dest.with_name(dest.name+'.joined')
        with tmp.open('wb') as out:
            for p in parts[dest]:
                with p.open('rb') as src:shutil.copyfileobj(src,out)
        if not check(tmp,f):raise ValueError('index checksum mismatch '+dest.name)
        tmp.replace(dest)
    checks={Path(f['path']).name:check(ROOT/f['path'],f) for f in files}
    if len(checks)!=15 or not all(checks.values()):raise ValueError('incomplete')
    (ROOT/'bm25.sha256').write_bytes(''.join(f'{v}  bm25/{k}\n' for k,v in sorted(checks.items())).encode())
    print('verified all 15')
if __name__=='__main__':main()
