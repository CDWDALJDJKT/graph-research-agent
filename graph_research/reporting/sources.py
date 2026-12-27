"""Diagnose evidence retrieval, grounding and failure after every answer is scored.

Use aggregate counts only. Coverage of an annotated page, a source window or a
quoted span says nothing by itself about entailment of the final claim.
"""
from collections import Counter
from pathlib import Path
import json
import os
from graph_research.agent.stage import registered, complete, ROOT, ARCHIVE, OUTPUT
from graph_research.retrieval.score_bcp import PRIVATE

VARIANT = 'qwen3-32b-bf16'


def read(p):
    return json.loads(p.read_bytes())


def evidence(tag, result):
    stats = read(PRIVATE/'evals'/VARIANT/'gr2'/tag/'answers/scores.json')
    assert len(stats) == 830 and sum(r['correct'] for r in stats.values()) == result['correct']
    c = Counter()
    segments = {k: Counter() for k in ('unjudged', 'parse_error', 'zero', 'partial', 'all')}
    seen = set()
    for raw in (ARCHIVE/tag/'trace.jsonl').open(encoding='utf8'):
        row = json.loads(raw)
        key = row['id']
        assert key not in seen
        seen.add(key)
        r = stats[key]
        assert 0 <= r['recall'] <= 1
        if not r['judged']:
            seg = 'unjudged'
        elif r['parse_error']:
            seg = 'parse_error'
        else:
            seg = 'zero' if r['recall'] == 0 else ('all' if r['recall'] == 1 else 'partial')
        segments[seg].update(n=1, correct=int(r['correct']), wrong=int(not r['correct']))
        windows = {}
        advanced = 0
        anchored = set()
        qs, changed, late = 0, 0, 0
        for e in row['events']:
            k = e['kind']
            if k == 'source_span':
                assert e['start'] < e['end'] and e['version']
                windows[(e['docid'], e['start'], e['end'])] = e['version']
                c['charged_window_tokens'] += e['end'] - e['start']
                advanced += e['end'] > 512
            elif k == 'verified_quote':
                assert (e['docid'], e['start'], e['end']) in windows
                anchored.add(e['docid'])
                c['quotes'] += 1
                late += e['start'] >= 512
            elif k == 'retrieval':
                qs += 1
                changed += '\nSource text: ' in e.get('intent', '')
            elif k == 'read_window':
                c['window_calls'] += 1
                c['window_hits'] += e['hit']
        c.update(n=1, queries=qs, quoted_questions=int(bool(anchored)), late_quotes=late,
                 late_quote_questions=int(bool(late)), extended_questions=int(bool(advanced)),
                 intent_updates=changed, changed_questions=int(bool(changed)),
                 emitted_citations=r['citations'], with_citation=int(bool(r['citations'])),
                 citation_precision_sum=r['citation_precision'], citation_recall_sum=r['citation_recall'],
                 retrieval_recall_sum=r['recall'])
    assert seen == set(stats)
    return dict(correct=result['correct'], totals=c, segments=segments,
                macro_pct={metric:100*c[metric+'_sum']/c['n'] for metric in
                           ('retrieval_recall', 'citation_precision', 'citation_recall')})


def main():
    os.umask(0o077)
    tags = registered('v3_search')
    assert len(tags) == 36
    summaries = {}
    for name in tags:
        complete(name)
        s = read(ROOT/'reports/gr2/bcp'/VARIANT/name/'summary.json')
        assert s['n'] == 830
        summaries[name] = s
    report = dict(scope='descriptive diagnostics only; segments are exclusive, unjudged then parse error first',
                  tags={k:evidence(k, s) for k,s in summaries.items()})
    (OUTPUT/'sources.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    (OUTPUT/'official.json').write_text(json.dumps(summaries, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    main()
