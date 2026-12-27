"""Sequential station operations. No resampling, no remote submission and no model credentials."""
import os
import argparse,os,json,sys,time,subprocess,fcntl
from pathlib import Path
from .host_service import RUN,LOG,ROOT,STOP,start,release,online,status
from graph_research.runtime.run import sha

OUTPUT=ROOT/'reports/gr3'
FROZEN=ROOT/'reports/gr2'
ARCHIVE=ROOT/'runs/gr2'
PLANS=ROOT/'v3lab/plans'
ORDER=['primary','prefix','repeat','cost','controls']


def stamp(*args):
    print(time.strftime('%F %T'),*args,flush=True)


def command(*args):
    stamp(*args)
    subprocess.run(args,cwd=ROOT,check=True,timeout=max(1,STOP-time.time()-120))


def invoke(mod,*args):
    command(sys.executable,'-u','-m',mod,*args)


def ready(name):
    if status(name) and online(name):
        return
    start(name)
    for _ in range(210):
        if online(name) and status(name):
            stamp('ready',name)
            return
        if not status(name):
            raise RuntimeError(name+' stopped prematurely')
        time.sleep(4)
    raise TimeoutError(name)


def complete(tag,split='bcp'):
    d=ARCHIVE/tag
    r=json.loads((d/'manifest.json').read_text())
    assert r['split']==split and r['tag']==tag
    assert r==json.loads((FROZEN/(r['freeze']+'.json')).read_text())['runs'][tag]
    assert len(set(r['ids']))=={'bcp':830,'hot':7405,'lb1':1150,'lb2':503}[split]
    ids=[json.loads(line)['id'] for line in (d/'pred.jsonl').open()]
    assert len(ids)==len(set(ids))==len(r['ids']) and set(ids)==set(r['ids'])
    saved=json.loads((d/'time.jsonl').read_text().splitlines()[-1])
    assert saved['sha']==sha(d/'pred.jsonl') and saved['resumed']+saved['completed']==len(ids)


def files(names):
    return ['v3lab/plans/'+name+'.txt' for name in names]


def registered(name):
    return json.loads((FROZEN/(name+'.json')).read_text())['runs']


def read():
    name='v3_reading'
    ready('gen0')
    if not (FROZEN/(name+'.json')).exists():
        invoke('v3lab.reading','freeze',name,*files(['reading']))
    invoke('v3lab.reading','run',name,*files(['reading']))
    for tag,r in registered(name).items():
        complete(tag,r['split'])
    invoke('v2lab.score_reading',*registered(name))
    invoke('v3lab.read_draft')
    for tag,controls in [('v3_readhot',['hp4_v2full','hp4_reflect']),('v3_readlb1',['l14_v2full','l14_strong']),
                         ('v3_readlb2',['l24_v2full','l24_strong'])]:
        invoke('v2lab.compare',tag,*controls,'--holm','--out',str(OUTPUT/tag))


def transfer():
    # Separate q4 service. The two methods on a given item always use the same port.
    ready('gen1')
    try:
        for env in ('local','live'):
            command('bash','v3eq/eq.sh','run','--env',env,'--ports','18902','--workers','4')
        command('bash','v3eq/eq.sh','score')
    finally:
        release('gen1')


def router():
    ready('gen0')
    ready('dev')
    invoke('v3lab.run','run','dev',*files(['router_dev']))


def register():
    assert not status('dev') and not status('gen1')
    ready('bcp')
    path=FROZEN/'v3_search.json'
    if not path.exists():
        invoke('v3lab.run','freeze','v3_search',*files(ORDER))
    frozen=json.loads(path.read_text())
    for p in files(ORDER):
        assert frozen['plans'][Path(p).name]==Path(p).read_text()
    tags=frozen['runs']
    assert len(tags)==36
    for tag,conf in tags.items():
        if tag.endswith('43'):
            ref=tags[tag[:-2]+'42']
            delta={k for k in ref if ref[k]!=conf[k]}
            assert delta=={'seed','tag'} and ref['seed']==42 and conf['seed']==43
    stamp('frozen',len(tags),'sha256',sha(path))


def generate():
    register()
    ready('gen0')
    for lane in ORDER:
        path=files([lane])[0]
        invoke('v3lab.run','run','v3_search',path)
        for line in Path(path).read_text().splitlines():
            complete(line.split()[2])
        stamp('BCP ANSWERS LOCKED',lane)
    for tag in registered('v3_search'):
        complete(tag)
    stamp('all BCP answers locked')
    release('bcp')
    release('gen0')


def main():
    os.umask(0o077)
    os.chdir(ROOT)
    assert int(os.environ['GR2_STOP'])==STOP
    opts=dict(read=read,transfer=transfer,router=router,register=register,generate=generate)
    name=sys.argv[1]
    lock=(RUN/(name+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp('begin',name)
    opts[name]()
    stamp('DONE',name)


if __name__=='__main__':
    main()
