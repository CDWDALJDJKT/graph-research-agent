"""Produce fixed method identifiers for BCP. No access to model answers or scores."""
from pathlib import Path

# Primary contrast to an isolated-vs-shared replay and to the high-performing
# external model/tool pair. Two independent launches, seeds fixed in advance.
PRIMARY=[
    ('joint','recover_auto_graph_gain'),
    ('shared','recover_auto_one_gain'),
    ('native','recover_auto_qwen'),
    ('sdk','recover_auto_bounded_sdk'),
    ('mask5','auto_mask5'),
    ('mask2','auto_mask2'),
    ('raser','recover_auto_graph_raser'),
    ('legacy','recover_auto_graph_legacy')
]
PREFIX=[
    ('fixed','recover_prefix_graph_gain'),
    ('v2','recover_prefix_v2'),
    ('prefixnative','recover_prefix_qwen'),
    ('prefixsdk','recover_prefix_bounded_sdk'),
    ('prefixmask','prefix_mask5'),
    ('prefixlegacy','recover_prefix_graph_legacy')
]
EXTRA=[
    ('nosplit','recover_auto_one_stop'),
    ('noroute','recover_auto_graph_stop'),
    ('nointent','recover_auto_fixed_gain'),
    ('alwaysverify','recover_auto_graph_verify'),
    ('alwayssearch','recover_auto_graph_search'),
    ('conf','recover_auto_graph_confidence'),
    ('noadopt','recover_auto_graph_raw'),
    ('noharm','recover_auto_graph_uncorrected'),
    ('maskoff','auto_mask0'),
    ('manual5','manual_mask5'),
    ('manual2','manual_mask2'),
    ('reserve','recover_auto_bounded_qwen'),
]
MATCHED=[
    ('limit38','recover_auto_bounded_qwen',38000),
    ('limit52','recover_auto_bounded_qwen',51840),
]
# Pre-declared grid for the efficiency comparison only, before any question is
# scored. No matching arm is silently removed for missing the 5% actual band.


def build():
    plans=Path('v3lab/plans')
    def emit(name,methods,seed):
        rows=[]
        for suffix,method,*lim in methods:
            tag=f'v3_{suffix}{seed}'
            rows.append(f'bcp {method} {tag} --ports 18901 --retriever 18907 --model q4 --concurrent 22 --ipt {lim[0] if lim else 65536} --opt 6144 --seed {seed}')
        output=plans/(name+'.txt')
        body='\n'.join(rows)+'\n'
        if output.exists():
            assert output.read_text()==body
        else:
            output.write_text(body)
    emit('primary',PRIMARY,42)
    emit('prefix',PREFIX,42)
    emit('repeat',list(reversed(PRIMARY)),43)
    emit('controls',EXTRA,42)
    emit('cost',MATCHED,42)


if __name__=='__main__':
    build()
