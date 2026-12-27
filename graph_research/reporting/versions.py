"""Export execution fingerprints and cost totals without benchmark records."""
from collections import Counter
from importlib import metadata
from pathlib import Path
import json
import os
import platform
from graph_research.agent.stage import ROOT, OUTPUT, ARCHIVE, complete
from graph_research.runtime.run import sha
from graph_research.reporting.effects import read
from graph_research.reporting.review import TAGS, SUFFIX
from graph_research.agent.audit import TARGETS


def registration(stem):
    path=ROOT/'reports/gr2'/(stem+'.json')
    obj=read(path)
    code,assets,runs={}, {}, {}
    totals=Counter()
    for tag,r in obj['runs'].items():
        complete(tag,r['split'])
        folder=ARCHIVE/tag
        for key,h in r['code'].items():
            assert h==code.setdefault(key,h) and sha(ROOT/key)==h
        for key,h in r['ingredients'].items():
            assert not Path(key).is_absolute()
            assert h==assets.setdefault(key,h)
        timing=json.loads((folder/'time.jsonl').read_text().splitlines()[-1])
        counts=Counter()
        for p in map(json.loads,(folder/'pred.jsonl').open()):
            counts.update(n=1,ipt=p['ipt'],opt=p['opt'],calls=p['calls'])
        counts.update(tokens=counts['ipt']+counts['opt'])
        totals.update(counts)
        runs[tag]=dict(method=r['method'],model=r['model'],split=r['split'],seed=r['seed'],
                       tokenizer=r['tokenizer'],weights=r['weights'],input_sha=r['source_sha256'],
                       answer_sha=timing['sha'],manifest_sha=sha(folder/'manifest.json'),
                       trace_sha_at_export=sha(folder/'trace.jsonl'),final_run=timing,cost=counts)
    if stem=='v3_search':
        assert len(runs)==36 and totals['n']==29880
    else:
        assert len(runs)==3 and totals['n']==9058
    return dict(name=stem,registration_sha=sha(path),timing=obj['timestamp'],plans=obj['plans'],
                code=code,dependencies=assets,runs=runs,total=totals)


def main():
    os.umask(0o077)
    private=ROOT/'private'
    dev=private/'gr3/development/manifest.json'
    d=read(dev)
    for k in ('source_sha','excluded'):
        d[k]={str((ROOT/p).relative_to(ROOT)):v for p,v in d[k].items()}
    eq=read(private/'gr3/eq/paired/freeze.json')
    extras={}
    for t in [s+'_draft' for s in TARGETS]+[s+SUFFIX for s in TAGS]:
        score=read(ROOT/'reports/gr2/bcp/qwen3-32b-bf16'/t/'summary.json')
        assert score['n']==830
        extras[t]=score
    env={k:metadata.version(k) for k in ('torch','transformers','tokenizers','lightgbm','numpy','aiohttp','scipy')}
    fast=sorted(p.name for p in (private/'gr2/fast/lib').glob('python*/site-packages/*.dist-info')
                if p.name.startswith(('torch-','transformers-','vllm-','tokenizers-')))
    data=dict(python=platform.python_version(),controller=env,inference=fast,development=d,
              training_schema=read(private/'gr3/router/paired/schema.json'),
              action_schema=read(private/'gr3/router/separate/schema.json'),
              evidencequest={k:eq[k] for k in ['github','hf','tasks_sha','versions']},
              search=registration('v3_search'),reading=registration('v3_reading'),diagnostics=extras)
    (OUTPUT/'versions.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    main()
