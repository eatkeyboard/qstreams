"""Second-process data/qualification and result arithmetic, before and after test."""
from pathlib import Path
import argparse
import math
import os
import statistics
from qstreams_test_v1.common import read, save, sha, digest

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--phase',choices=['qualification','results'],required=True);a=p.parse_args()
    root=a.root;plan=read(root/'plan.json');checks=0
    def check(ok,why):
        nonlocal checks
        if not ok: raise RuntimeError(why)
        checks+=1
    if a.phase=='qualification':
        from qstreams_test_v1.data import audit_test
        # New data body/index SHA and exclusion join are independently rerun.
        d=audit_test(root/'data/test-data',root/'data/excluded.sqlite')
        check(d==read(root/'data/data-build-review.json'),'independent test-data audit')
        qualifications={}
        for entry in plan['models']:
            q=read(root/'qualifications'/f"{entry['run']}.json")
            check(q['run']==entry['run'] and q['plan_sha256']==plan['sha256'],'run/plan')
            check(q['checkpoint_sha256']==entry['checkpoint']['sha256'],'checkpoint')
            score=q['score'];check(score['tokens']==8192 and score['window_ids']==list(range(8)),'dev coverage')
            diff=[x-y for x,y in zip(score['sample_ce'],entry['reference_dev_0_7'])]
            check(len(diff)==8 and all(math.isfinite(x) and abs(x)<=1e-7 for x in diff),'saved CE reproduction')
            check(diff==q['saved_ce_differences'],'saved difference arithmetic')
            check(q['status']=='passed' and all(v is True for v in q['gates'].values()),'hard gates')
            check('aten::_scaled_dot_product_flash_attention' in q['operations'],'actual forward')
            check(q['peak_allocated_bytes']<=28*2**30 and q['peak_reserved_bytes']<=30*2**30,'resources')
            check(abs(math.fsum(score['sample_ce'])/8-score['ce'])<=2e-10,'mean dev CE')
            check(abs(math.exp(score['ce'])-score['ppl'])<=2e-8,'dev PPL')
            qualifications[entry['run']]=digest(q)
        admission={'status':'passed','plan_sha256':plan['sha256'],'qualified_models':162,
                   'test_manifest_sha256':d['manifest_sha256'],'data_review_sha256':digest(d),
                   'qualifications':qualifications,'scope':'T1 full-sequence scoring only; original labels retained'}
        save(root/'admission.json',admission)
        save(root/'qualification-review.json',{'status':'passed','pid':os.getpid(),'checks':checks,
             'models':162,'data_review':d,'admission_sha256':sha(root/'admission.json')})
    else:
        admission=read(root/'admission.json');cells={};results={}
        for entry in plan['models']:
            row=read(root/'scores'/f"{entry['run']}.json")
            check(row['plan_sha256']==plan['sha256'] and row['checkpoint_sha256']==entry['checkpoint']['sha256'],'score provenance')
            check(row['test_manifest_sha256']==admission['test_manifest_sha256'] and row['admission_sha256']==digest(admission),'test admission')
            check(row['tokens']==8388608 and row['window_ids']==list(range(8192)),'test coverage')
            check(len(row['sample_ce'])==8192,'test window count')
            for x in row['sample_ce']: check(math.isfinite(x),'finite window CE')
            mean=math.fsum(row['sample_ce'])/8192
            check(abs(mean-row['ce'])<=2e-10 and abs(math.exp(mean)-row['ppl'])<=2e-8,'CE/PPL')
            cells.setdefault(entry['condition'],{})[entry['seed']]=mean
            results[entry['run']]=row
        summaries={c:{'by_seed':v,'mean':statistics.mean(v.values()),'sample_sd':statistics.stdev(v.values())} for c,v in cells.items()}
        comparisons={}
        for name,w in plan['contrasts'].items():
            values={s:math.fsum(weight*cells[c][s] for c,weight in w.items()) for s in (1001,2002,3003)}
            comparisons[name]={'weights':w,'by_seed':values,'mean':statistics.mean(values.values()),'sample_sd':statistics.stdev(values.values())}
        # Cross-check a distinct result-summary implementation as well.
        from qstreams_test_v1.statistics import summarize
        expected=summarize(plan,results)
        check(expected['cells']==summaries and expected['contrasts']==comparisons,'independent aggregate implementation')
        save(root/'test-statistics.json',{'cells':summaries,'contrasts':comparisons,'replication_unit':'training_seed',
             'plan_sha256':plan['sha256'],'test_manifest_sha256':admission['test_manifest_sha256']})
        save(root/'results-review.json',{'status':'passed','pid':os.getpid(),'checks':checks,'scores':162,
             'conditions':54,'window_count':162*8192,'statistics_sha256':sha(root/'test-statistics.json'),
             'scope':'Saved CE and seed arithmetic; no forward rerun or reconstruction of activations'})

if __name__=='__main__': main()
