"""Frozen V3 reading adapter. Original V2 runtime, split guards, model and scorers."""
import aiohttp
import os,sys,json
from pathlib import Path
from graph_research.runtime import run
from graph_research.runtime.fresh import single_use
from graph_research.reader_v3 import solve

original=run.fingerprint
base=run.solve_docs


def fingerprint(a):
    assert a.split not in run.SEARCH and a.tag.startswith('v3_')
    files=original(a)
    for f in [Path(__file__),run.ROOT/'v2lab/fresh.py',run.ROOT/'v3lab/station.py',
              run.ROOT/'v3reader/__init__.py',run.ROOT/'v3reader/memory.py']:
        files[str(f.relative_to(run.ROOT))]=run.sha(f)
    return files


async def dispatch(a,x,c):
    if a.method=='gr3read':
        return await solve(a.method,x,c)
    return await base(a,x,c)


def main():
    os.umask(0o077)
    aiohttp.ClientSession=single_use
    run.fingerprint=fingerprint
    run.solve_docs=dispatch
    from graph_research.runtime.batch import freeze_files,run_batch,plan
    mode,name,*files=sys.argv[1:]
    assert name.startswith('v3_') or name=='dev'
    plans=[Path(f) for f in files]
    if mode=='freeze':
        assert name!='dev'
        return freeze_files(plans,name)
    assert mode=='run'
    for path in plans:
        if name=='dev':
            assert all(a.split in run.DEV for a in plan(path,name))
        else:
            cfg=json.loads((run.ROOT/'reports/gr2'/(name+'.json')).read_bytes())
            assert cfg['plans'][path.name]==path.read_text()
        run_batch(path,name)


if __name__=='__main__':
    main()
