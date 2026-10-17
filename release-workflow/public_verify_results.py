"""Independent standard-library arithmetic over the released saved measurements."""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, statistics as st

def read(p):return json.loads(p.read_text(encoding='utf-8'))
checks=0
def same(a,b,tol=1e-11):
    global checks
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol*max(1,abs(a),abs(b)),(a,b)
    checks+=1
def summary(x,y):
    for a,b in zip(x,y['values']):same(a,b)
    same(st.mean(x),y['mean']);same(st.stdev(x),y['sample_sd'])

def verify(root):
    global checks
    d=read(root/'results/paper-data.json');seeds=[1001,2002,3003]
    assert len(d['runs'])==162 and len(d['cells'])==54 and len(d['contrasts'])==279
    index={(r['condition'],r['seed']):r for r in d['runs']}
    assert len(index)==162
    labels={v:sum(r['original_numeric_status']==v for r in d['runs']) for v in ['passed','numerical_failure']}
    assert labels=={'passed':91,'numerical_failure':71}
    score_windows=0
    for r in d['runs']:
        s=read(root/'evidence/t1/scores'/(r['run']+'.json'))
        assert s['tokens']==8388608 and s['window_ids']==list(range(8192))
        assert len(s['sample_ce'])==8192
        same(st.mean(s['sample_ce']),s['ce']);same(s['ce'],r['test_ce'])
        assert hashlib.sha256((root/'evidence/t1/scores'/(r['run']+'.json')).read_bytes()).hexdigest()==r['score_sha256']
        for v in s['sample_ce']:assert math.isfinite(v)
        score_windows+=len(s['sample_ce'])
    for c in d['cells']:
        for split in ['dev','test']:
            vals=[index[(c['condition'],s)][split+'_ce'] for s in seeds]
            summary(vals,c[split])
    for name,c in d['contrasts'].items():
        vals={}
        for split in ['dev','test']:
            vals[split]=[sum(w*index[(condition,s)][split+'_ce'] for condition,w in c['weights'].items()) for s in seeds]
            summary(vals[split],c[split])
        summary([a-b for a,b in zip(vals['test'],vals['dev'])],c['test_minus_dev'])
    assert len(d['mechanism_rows'])==243
    positive=0
    for r in d['mechanism_rows']:
        same(r['ce_mean']-r['baseline_ce_mean'],r['delta_ce_mean'])
        if r['name']!='baseline':positive+=r['delta_ce_mean']>0
    assert positive==216,positive
    sd=d['sd1'];assert len(sd['models'])==12 and len(sd['responses'])==5628 and len(sd['native'])==750
    native={(r['run'],r['layer'],r['slot']):r for r in sd['native']}
    for r in sd['native']:
        assert not (r['readout']=='main' and r['layer']==16 and r['slot']!=0)
    for r in sd['responses']:
        # Preserve the accepted finite-response scalar and its original baseline.
        if 'baseline_ce' in r and 'ce' in r:same(r['ce']-r['baseline_ce'],r['delta'])
        if r.get('target') in ['0','1','2','3']:
            n=native.get((r['run'],r['layer'],int(r['target'])))
            if n and 'prediction' in r:same((1-r['gain'])*n['S'],r['prediction'])
    large=[r for r in sd['response_groups'] if r['gain'] in [0,.5,1.5,2]]
    assert len(large)==1248 and all(r['delta']['mean']>0 for r in large)
    for r in sd['response_groups']:
        vals=[r['delta']['by_seed'][str(s)] for s in seeds]
        same(st.mean(vals),r['delta']['mean']);same(st.stdev(vals),r['delta']['sample_sd'])
    return dict(status='passed',pid=os.getpid(),checks=checks,models=162,conditions=54,contrasts=279,
        test_windows=score_windows,mechanism_conditions=243,sd1_conditions=5628,
        original_numerical_labels=labels,unit='training seed; paired within condition and seed',
        recomputation='saved scalar/window arithmetic, not original activations, gradients or GPU inference')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path)
    a=p.parse_args();result=verify(a.root)
    if a.output:
        if a.output.exists():raise FileExistsError(a.output)
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=True,indent=2),encoding='utf-8')
    print(json.dumps(result))
