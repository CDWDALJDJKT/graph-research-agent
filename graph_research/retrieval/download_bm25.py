"""Download only the BrowseComp-Plus BM25 index, verifying all 15 upstream objects."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, time, requests
REV='b3f37f70c33829eb09d04784a54277a31871fd63'
ROOT=Path('private/gr2/indexes')
REPO='Tevatron/browsecomp-plus-indexes'

def check(p, f):
    if not p.exists() or p.stat().st_size!=f['size']: return None
    sha = hashlib.sha256()
    blob = hashlib.sha1(('blob %d\0'%f['size']).encode())
    with p.open('rb') as r:
        for chunk in iter(lambda:r.read(2**20),b''):
            sha.update(chunk)
            blob.update(chunk)
    if (f.get('lfs') and sha.hexdigest()==f['lfs']['oid']) or (not f.get('lfs') and blob.hexdigest()==f['oid']):
        return sha.hexdigest()

def fetch(f):
    p=ROOT/f['path']
    tmp=p.with_suffix(p.suffix+'.part')
    url=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{f['path']}"
    for attempt in range(12):
        digest=check(p,f)
        if digest: return p.name, digest
        if tmp.exists() and tmp.stat().st_size>=f['size']:
            if check(tmp,f):
                tmp.replace(p)
                return p.name,check(p,f)
            tmp.unlink()
        off=tmp.stat().st_size if tmp.exists() else 0
        try:
            with requests.get(url,headers={'Range':f'bytes={off}-'} if off else {},stream=True,timeout=(20,100)) as r:
                r.raise_for_status()
                if r.status_code==206 and not r.headers['Content-Range'].startswith(f'bytes {off}-'):raise ValueError('range')
                mode='ab' if r.status_code==206 else 'wb'
                with tmp.open(mode) as out:
                    for data in r.iter_content(1024*512):
                        out.write(data)
                if not check(tmp,f):raise ValueError('incomplete')
                tmp.replace(p)
                print(p.name,p.stat().st_size,'verified',flush=True)
                return p.name,check(p,f)
        except Exception as e:
            print(p.name, type(e).__name__, getattr(getattr(e,'response',None),'status_code',''), off,flush=True)
            time.sleep(min(25,2*(attempt+1)))
    raise RuntimeError(p.name)

if __name__=='__main__':
    (ROOT/'bm25').mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/bm25'
    r=requests.get(url,timeout=60)
    r.raise_for_status()
    files=r.json()
    if len(files)!=15 or sum(f['size'] for f in files)!=2170624147 or any(str(Path('bm25',Path(f['path']).name).as_posix())!=f['path'] for f in files): raise ValueError('unexpected index contents')
    (ROOT/'bm25.files.json').write_text(json.dumps(files,indent=2))
    with ThreadPoolExecutor(5) as pool:
        results=dict(pool.map(fetch,sorted(files,key=lambda f:-f['size'])))
    (ROOT/'bm25.sha256').write_text(''.join(f'{digest}  bm25/{name}\n' for name,digest in sorted(results.items())),encoding='utf8',newline='\n')
    print('verified',len(results))
