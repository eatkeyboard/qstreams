import json
import numpy as np
from qstreams_v2_32.artifacts import atomic_json,file_hash,read_json
from qstreams_v2_32.config import CONDITIONS,SEEDS,formal_order

def test_complete_report_arrays_costs_plots_and_independent_check(tmp_path,monkeypatch):
    import qstreams_v2_32.report as r
    monkeypatch.setattr(r,'require_evaluation_admission',lambda root:{'fixture':True})
    atomic_json(tmp_path/'evaluation-complete.json',{'status':'complete'})
    atomic_json(tmp_path/'freeze.json',{'conditions':{c.key:{'runtime':{'compiled':False,'micro_batch':1}} for c in CONDITIONS}})
    for row in formal_order():
        key,seed=row['condition'],row['seed'];c=next(c for c in CONDITIONS if c.key==key)
        d=tmp_path/'formal'/f'{seed}-{key}'
        atomic_json(d/'audit.json',{'numerical_status':'passed' if seed==1001 else 'passed_measured','numerical_failures':[]})
        atomic_json(d/'result.json',{'tokens':999981056,'elapsed_seconds':1000.,'peak_allocated_bytes':123456})
        (d/'dev.jsonl').write_text('\n'.join(json.dumps({'step':i*1000,'ce':5.-i*.02}) for i in range(1,31)),encoding='utf-8')
        for split in ('dev','holdout'):
            p=tmp_path/'evaluation'/f'{seed}-{key}-{split}.json';p.parent.mkdir(parents=True,exist_ok=True)
            val=3.8+.001*next(i for i,v in enumerate(CONDITIONS) if v.key==key)+(seed/1001)*.0001
            np.savez(p.with_suffix('.npz'),sample_ce=np.full(8192,val),window_ids=np.arange(8192))
            atomic_json(p,{'ce':val,'arrays_sha256':file_hash(p.with_suffix('.npz'))})
    for seed in SEEDS:atomic_json(tmp_path/'diagnostics'/f'gates-{seed}.json',{'constant_gates':np.ones((63,3)).tolist()})
    output=r.report(tmp_path)
    assert len(output['figures'])==8 and output['visual_review']=='not_run'
    assert all((tmp_path/'report'/n).stat().st_size>1000 for n in output['figures'])
    assert r.independent_verify(tmp_path)['status']=='passed'
    value=read_json(tmp_path/'report/statistics.json');value['rows'][0]['ce']+=.001
    atomic_json(tmp_path/'report/statistics.json',value)
    import pytest
    with pytest.raises(RuntimeError,match='mean mismatch'):r.independent_verify(tmp_path)
