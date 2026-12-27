"""Transport-only launcher after a dead keep-alive socket. No inference overrides.

Run in its own process. No change to the frozen experiment, sampler or
score. The launcher hash is recorded separately for the affected invocation.
"""
import os,sys,asyncio,runpy,json,hashlib,time
from pathlib import Path
import aiohttp
from .run import ROOT
Original=aiohttp.ClientSession
def single_use(*args,**kwargs):
    if 'connector' in kwargs:raise ValueError('unexpected connector')
    kwargs['connector']=aiohttp.TCPConnector(force_close=True)
    return Original(*args,**kwargs)
if __name__=='__main__':
    os.umask(0o077)
    target=sys.argv.pop(1)
    if target not in ('v2lab.run','v2lab.research','v2lab.recovery','v2lab.trials','v2lab.batch'):
        raise ValueError(target)
    rec=dict(module=target,command=sys.argv[1:],start=time.time(),
             force_close=True,sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (ROOT/'reports/gr2/transport.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
    aiohttp.ClientSession=single_use
    if target=='v2lab.run':
        from .run import parser,execute
        asyncio.run(execute(parser().parse_args()))
    else:runpy.run_module(target,run_name='__main__')
