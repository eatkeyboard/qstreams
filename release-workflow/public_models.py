"""CPU construction of the exact accepted architecture inventory; no pretrained weights."""
from pathlib import Path
import argparse, json, os, sys, gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def inventory():
    return json.loads((ROOT/'metadata/t1/plan.json').read_text())['models']

def build(run):
    from qstreams_test_v1.loader import builder
    rows=inventory();row=next(r for r in rows if r['run']==run)
    ids=json.loads((ROOT/'metadata/t1/accepted-identities.json').read_text())
    construct,validate=builder(row['batch']);validate(ids[run])
    # The historical identity selects equations and initialization only. New random weights.
    model=construct(ids[run],'cpu')
    assert sum(p.numel() for p in model.parameters())==row['parameters']
    return model,row

def smoke():
    import torch
    from dataclasses import replace
    from qstreams_v2_32.training import rng_state
    from qstreams_test_v1.evaluation import tree_equal
    torch.set_num_threads(2)
    tested=[]
    for row in inventory():
        if row['seed']!=1001:continue
        model,_=build(row['run']);model.eval().requires_grad_(False)
        model.runtime=replace(model.runtime,micro_batch=1,compiled=False,prefetch=0)
        before=rng_state()
        x=torch.tensor([[11,22,33,44]],dtype=torch.long)
        with torch.no_grad():a=model(x).hidden;b=model(x).hidden
        assert torch.equal(a,b) and torch.isfinite(a).all() and tree_equal(before,rng_state())
        tested.append({'run':row['run'],'parameters':row['parameters'],'shape':list(a.shape)})
        del model,a,b;gc.collect()
    assert len(tested)==54
    return {'status':'passed','pid':os.getpid(),'conditions':54,'checks':'exact production builder, parameter count, finite repeated forward and RNG','models':tested,'weights':'new CPU initialization only','GPU_executed':False}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['list','smoke','model']);p.add_argument('--run');p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.action=='list':result=[{k:r[k] for k in ['run','batch','family','mode','seed','parameters']} for r in inventory()]
    elif a.action=='model':
        if not a.run:p.error('--run required')
        m,r=build(a.run);result={'run':r['run'],'type':type(m).__name__,'parameters':sum(p.numel() for p in m.parameters()),'pretrained':False}
    else:result=smoke()
    if a.output:
        if a.output.exists():raise FileExistsError(a.output)
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=True,indent=2),encoding='utf-8')
    print(json.dumps(result if a.action!='smoke' else {k:v for k,v in result.items() if k!='models'}))
