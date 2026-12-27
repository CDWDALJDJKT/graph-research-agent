"""Measure first-window/current-window mismatch from the frozen hybrid traces.

No gold, no inference and no re-ranking. Rerun only the original deterministic
window extractor on the same document IDs and check the saved reader outputs.
"""
from .hybrid import Engine, Corpus, BASE
from graph_research.graph.graph import Step,render
from transformers import AutoTokenizer
import sys,json,os
from collections import Counter
from pathlib import Path

def audit(tag,service):
    root=Path("runs/gr2")/tag
    meta=json.loads((root/'manifest.json').read_bytes())
    assert meta['split']=='bcp' and meta['retriever']==18906 and (root/'time.jsonl').exists()
    counts=Counter()
    for line in (root/'trace.jsonl').open():
        trace=json.loads(line)
        memo={}
        affected=lost=False
        for ev in trace['events']:
            if ev['kind']=='retrieval':
                q=ev['query']
                latest={k:service.text(k,q) for k in ev['docids']}
                counts.update(positions=len(latest),repeat=len(set(latest)&set(memo)))
                first={k:memo.setdefault(k,v) for k,v in latest.items()}
                changed=sum(v!=first[k] for k,v in latest.items())
                affected|=bool(changed)
                counts.update(different=changed,different_nodes=int(bool(changed)),nodes=1)
                reply=''
            if ev.get('role')=='read_results' and ev['kind']=='llm':
                reply=render(ev['output'])
            if ev['kind']=='search_node':
                before=Step.read(ev['node'],None,q,latest,reply,'')
                after=Step.read(ev['node'],None,q,first,reply,'')
                assert [k for k,_ in before.quotes]==ev['quote_sources']
                counts.update(matched_before=len(before.quotes),matched_first=len(after.quotes),
                              lost=int(bool(after.quotes and not before.quotes)),
                              gained=int(bool(before.quotes and not after.quotes)),
                              different_candidate_sets=int(set(before.sources)!=set(after.sources)))
                lost|=bool(after.quotes and not before.quotes)
        counts.update(questions=1,questions_changed=int(affected),questions_with_lost_span=int(lost))
    assert counts['questions']==830
    out=Path("reports/gr2")/'windows'
    out.mkdir(exist_ok=True)
    (out/(tag+'.json')).write_text(json.dumps(dict(run=tag,**counts),indent=2))
    print(tag,dict(counts),flush=True)

if __name__=='__main__':
    os.umask(0o077)
    service=Engine.__new__(Engine)
    service.corpus=Corpus()
    service.tokenizer=AutoTokenizer.from_pretrained(BASE/'qwen_tokenizer',local_files_only=True)
    service.extract='focus'
    try:
        for tag in sys.argv[1:]:audit(tag,service)
    finally:service.close()
