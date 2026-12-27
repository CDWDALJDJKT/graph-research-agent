"""Completed-run economics. Integrate 30-second per-GPU board power, not whole-server energy.
Estimate card occupancy only for complete, uninterrupted, unshared measurements.
"""
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import argparse,csv,json,hashlib,math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'runs/gr2'
BASE=ROOT/'reports/gr2'
def load(p):return json.loads(p.read_bytes())
def lines(p):
    with p.open() as f:
        for l in f:yield json.loads(l)
def power():
    data=defaultdict(list)
    for row in csv.reader((ROOT/'logs/gr2/power2.csv').read_text().splitlines(),skipinitialspace=True):
        if len(row)!=5:continue
        try:
            t=datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f').timestamp()
            data[int(row[1])].append((t,float(row[4])))
        except ValueError:continue
    return data
def integral(samples,t0,t1):
    z=np.array(samples)
    if not len(z):return None
    t,w=z.T
    if t0<t[0] or t1>t[-1]:return None
    idx=(t>t0)&(t<t1)
    times=np.concatenate([[t0],t[idx],[t1]])
    gaps=np.diff(times)
    if gaps.max()>65:return None
    watts=np.interp(times,t,w)
    return float(np.sum((watts[1:]+watts[:-1])*.5*gaps)/3600000)
def finite(v):
    return None if v is None else round(v,6)
def costs(name,powers):
    f=RUNS/name
    c=load(f/'manifest.json')
    timing=list(lines(f/'time.jsonl'))
    pred=list(lines(f/'pred.jsonl'))
    n=len(pred)
    assert n==len(c['ids']) and {r['id'] for r in pred}==set(c['ids'])
    assert hashlib.sha256((f/'pred.jsonl').read_bytes()).hexdigest()==timing[-1]['sha']
    assert c==load(BASE/(c['freeze']+'.json'))['runs'][name]
    sockets=set(i for t in timing for i in t['ports'])
    assert sockets<={18901,18902}
    wall=sum(t['wall_s'] for t in timing)
    energy=[integral(powers[s-18901],t['start'],t['start']+t['wall_s']) for t in timing for s in t['ports']]
    approx=None if None in energy else round(sum(energy),6)
    warnings=[]
    if timing[-1]['resumed']:warnings.append('resumed_wall_partial')
    if name=='b4qwen':warnings.append('briefly_shared_with_sdk_protocol_probe')
    if c['retriever']==18907:warnings.append('report_encoder_card_separately')
    if c['retriever']==18906:warnings.append('CPU_cache_shared')
    cost={k:round(mean(r[k] for r in pred),4) for k in ('ipt','opt','calls','searches','cuts','index_s')}
    latency=[r['latency'] for r in pred]
    s=dict(tag=name,split=c['split'],method=c['method'],model=c['model'],n=n,backend=sorted({r['backend'] for r in pred}),
        **cost,total_tokens=round(cost['ipt']+cost['opt'],4),
        unsubmitted=sum(not r['pred'].strip() for r in pred),wall_s=round(wall,3),
        max_concurrent=max(t['concurrent']*len(t['ports']) for t in timing),items_second=round(n/wall,5),
        generator_s_per_item=round(sum(t['wall_s']*len(t['ports']) for t in timing)/n,5),
        latency_p50_s=round(float(np.percentile(latency,50)),3),latency_p95_s=round(float(np.percentile(latency,95)),3),
        estimated_generator_kWh=approx,notes=warnings)
    if c['retriever']==18907 and len(sockets)==1:
        other=1-(min(sockets)-18901)
        values=[integral(powers[other],t['start'],t['start']+t['wall_s']) for t in timing]
        if all(x is not None for x in values):s['estimated_encoder_kWh']=round(sum(values),6)
    if timing[-1]['resumed']:
        # The last process knows nothing about wall time from earlier attempts.
        s['last_segment']={'n':timing[-1]['completed'],'wall_s':s['wall_s'],
            'estimated_generator_kWh':s['estimated_generator_kWh'],'max_concurrent':s['max_concurrent']}
        for k in ('wall_s','estimated_generator_kWh','generator_s_per_item','items_second','max_concurrent','estimated_encoder_kWh'):
            if k in s:s[k]=None
    if c['method']=='goa_sources':
        # Logical cost includes all original workers, but time and energy for this
        # invocation measure only loading the cache and executing the new manager.
        s['notes'].append('replayed_workers_full_token_cost_manager_time_only')
        s['incremental_manager']={k:s[k] for k in ('wall_s','estimated_generator_kWh',
            'generator_s_per_item','items_second','latency_p50_s','latency_p95_s')}
        for k in s['incremental_manager']:s[k]=None
    if c['split']=='bcp':
        kinds=Counter()
        status=Counter()
        last=Counter()
        llm=Counter()
        retr=0.
        for row in lines(f/'trace.jsonl'):
            for e in row['events']:
                k=e['kind']
                kinds[k]+=1
                if k=='llm':llm[e['role']+'_'+e['reason']]+=1
                if k=='sdk_end':status[e['status']]+=1
                if k=='retrieval':retr+=e['seconds']
                if k=='search_close':last[e['trigger']]+=1
        s.update(retrieval_latency_sum_s=round(retr,3),calls_by_stop_reason=dict(llm),
                 sdk_status=dict(status),exit_cause=dict(last),events=dict(kinds))
    return s
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='*')
    args=ap.parse_args()
    names=args.names
    if not names:
        names=[p.parent.name for p in sorted(RUNS.glob('*/time.jsonl')) if
               load(p.parent/'manifest.json')['split'] in ('lb1','lb2','bcp','hot')]
    p=power()
    report=BASE/'costs'
    report.mkdir(exist_ok=True)
    for name in names:
        r=costs(name,p)
        (report/(name+'.json')).write_text(json.dumps(r,indent=2))
        print(name,r['n'],r['unsubmitted'],r['total_tokens'],r['generator_s_per_item'],r['estimated_generator_kWh'])
if __name__=='__main__':main()
