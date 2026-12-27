"""Official paired scoring of the V2 read result immediately before the new gate."""
import json
from collections import Counter
from .stage import ARCHIVE,OUTPUT,registered,complete,invoke


def main():
    notes={}
    for tag,conf in registered('v3_reading').items():
        split=conf['split']
        complete(tag,split)
        d=ARCHIVE/tag
        full=d/'pred.jsonl'
        replay=d/'pre_gate.jsonl'
        scores=d/'paired_gate.json'
        outputs={r['id']:r for r in map(json.loads,full.open())}
        counts=Counter()
        seen=set()
        with replay.open('w') as f:
            for entry in map(json.loads,(d/'trace.jsonl').open()):
                ident=entry['id']
                assert ident not in seen
                seen.add(ident)
                before,=[e for e in entry['events'] if e['kind']=='pre_gate_v2']
                cur=outputs[ident]
                counts[cur['details']['gate']]+=1
                counts['changed_output']+=int((cur['pred'],cur.get('sp',[]))!=(before['pred'],before['sp']))
                f.write(json.dumps(dict(id=ident,pred=before['pred'],sp=before['sp']),ensure_ascii=False)+'\n')
        assert seen==outputs.keys()
        invoke('assessment.gr_score','--split',split,'--pred',str(full),'--baseline',str(replay),'--out',str(scores))
        data=json.loads(scores.read_text())
        assert data['summary']['missing']==0 and data['baseline']['missing']==0
        notes[tag]=dict(counts=counts,primary=data['primary'],score=data['summary']['score'],
                        pre_gate=data['baseline']['score'],comparison=data['paired']['groups']['all'])
    (OUTPUT/'reading_gate.json').write_text(json.dumps(notes,indent=2))


if __name__=='__main__':
    main()
