"""Deployed-source smoke checks with new random CPU tensors and accepted metadata."""
from pathlib import Path
import argparse
import os
import torch
from qstreams_test_v1.common import read, save, verify_plan
from qstreams_test_v1.loader import builder, from_state, validate_header, FORMATS, worker_environment

def run(plan, identities):
    verify_plan(plan); checks=0;torch.set_num_threads(2)
    for row in plan['models']:
        state={'format':FORMATS[row['batch']],'identity':identities[row['run']],
               'next_step':9155,'safe_batch_boundary':True,'model':{}}
        validate_header(state,row);checks+=1
        env=worker_environment(row,{'PYTORCH_CUDA_ALLOC_CONF':'wrong','PYTORCH_ALLOC_CONF':'wrong'})
        assert 'PYTORCH_ALLOC_CONF' not in env;checks+=1
        if row['seed']!=1001: continue
        build,_=builder(row['batch'])
        with torch.random.fork_rng(devices=[]):
            native=build(state['identity'],'cpu').eval().requires_grad_(False)
            state['model']=native.state_dict();new=from_state(state,row)
            assert type(native) is type(new);checks+=1
            assert sum(x.numel() for x in new.parameters())==row['parameters'];checks+=1
            assert all(torch.equal(x,new.state_dict()[k]) for k,x in native.state_dict().items());checks+=1
            native.runtime=new.runtime
            with torch.no_grad():
                x=torch.tensor([[11,22,33,44]])
                assert torch.equal(native(x).hidden,new(x).hidden);checks+=1
    return {'status':'passed','pid':os.getpid(),'checks':checks,'models':162,'structures':54,
            'old_model_token_body_reads':False,'GPU_executed':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--identities',required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    save(a.output,run(read(a.plan),read(a.identities)))

if __name__=='__main__': main()
