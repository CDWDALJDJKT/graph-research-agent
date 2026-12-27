"""Freeze method/dataset/budget identities, run one lane, checkpoint per question."""
from .run import *
import sys,shlex,subprocess
def plan(f,freeze):
    for l in f.read_text().splitlines():
        args=shlex.split(l,comments=True)
        if args:yield parser().parse_args(args+['--freeze',freeze])
def freeze_files(files,name):
    index={}
    path=ROOT/'reports/gr2'/f'{name}.json'
    datasets_by_split={}
    for file in files:
        for a in plan(file,name):
            assert a.tag not in index
            key=(a.split,a.multi)
            if key not in datasets_by_split:
                fn,items,_=datasets(a)
                ids=[str(x.get('id',x.get('qid'))) for x in items]
                datasets_by_split[key]=(ids,sha(fn))
                del items
            ids,sig=datasets_by_split[key]
            search=a.split=='bcp'
            if a.ipt is None:a.ipt=65536 if search else 32000
            if a.opt is None:a.opt=3072 if search else 1536
            m=MODELS[a.model]
            cfg={k:v for k,v in vars(a).items() if k not in ['ports','concurrent']}
            cfg.update(ids=ids,source_sha256=sig,code=fingerprint(a),ingredients=ingredients(a),tokenizer=sha(m/'tokenizer.json'),
                       weights=sha(m/'source.json') if (m/'source.json').exists() else sha(m/'config.json'))
            index[a.tag]=cfg
    with path.open('x') as f:f.write(dump(dict(runs=index,timestamp=time.time(),plans={i.name:i.read_text() for i in files})))
    print(path,len(index),sha(path))
def run_batch(file,name):
    for a in plan(file,name):
        if (RUNS/a.tag/'time.jsonl').exists():continue
        print(time.strftime('%F %T'),a.tag,'running',flush=True)
        async def do():
            try:await execute(a)
            finally:pass
        asyncio.run(do())
if __name__=='__main__':
    mode,name,*files=sys.argv[1:]
    if mode=='freeze':freeze_files([Path(f) for f in files],name)
    elif mode=='run':
        for f in files:run_batch(Path(f),name)
    else:raise ValueError(mode)
