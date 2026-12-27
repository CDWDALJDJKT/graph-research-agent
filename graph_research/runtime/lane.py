"""Wait for a local GPU lane to finish, then evaluate a pre-registered schedule."""
from pathlib import Path
import argparse,sys,json,time,os,subprocess
from .batch import plan
from .run import ROOT,RUNS,DEADLINE,sha,DEV
def invoke(*argv):
    print(time.strftime("%F %T"), *argv,flush=True)
    remain=int(DEADLINE-time.time())
    if remain<=300:raise TimeoutError("time boundary")
    subprocess.run([sys.executable,"-u","-m",*argv],cwd=ROOT,timeout=remain,check=True)
def completed(tag):
    f=RUNS/tag/'time.jsonl'
    if not f.exists() or not f.stat().st_size:return False
    status=json.loads(f.read_bytes().splitlines()[-1])
    n=len(json.loads((RUNS/tag/'manifest.json').read_bytes())['ids'])
    assert status['completed']+status['resumed']==n and status['sha']==sha(RUNS/tag/'pred.jsonl')
    return True
def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('freeze')
    parser.add_argument('schedule',type=Path)
    parser.add_argument('--after',default=None)
    parser.add_argument('--dev',type=Path)
    a=parser.parse_args()
    if a.after:
        print('waiting for',a.after,flush=True)
        while not completed(a.after):
            if DEADLINE-time.time()<300:raise TimeoutError('time boundary')
            time.sleep(20)
    if a.dev:
        assert all(r.split in DEV for r in plan(a.dev,'dev'))
        invoke("v2lab.batch","run","dev",str(a.dev))
    table=json.loads((ROOT/'reports/gr2'/(a.freeze+'.json')).read_bytes())
    if table['plans'][a.schedule.name]!=a.schedule.read_text():
        raise ValueError("Schedule differs from frozen plan")
    for r in plan(a.schedule,a.freeze):
        if not completed(r.tag):
            args=next(s for s in a.schedule.read_text().splitlines() if len(s.split())>=3 and s.split()[2]==r.tag)
            invoke("v2lab.run",*args.split(),"--freeze",a.freeze)
        assert completed(r.tag)
        if r.split not in DEV and r.split!='bcp':
            invoke('v2lab.score_reading',r.tag,*(['--delta-v1'] if not r.multi and r.method in ('fusion','v2full') else []))
    print("LANE COMPLETE",a.schedule.name,flush=True)
if __name__=='__main__':main()
