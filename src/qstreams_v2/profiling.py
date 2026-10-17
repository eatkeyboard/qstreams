"""Independent, bounded execution candidates; same science and effective batch."""
from dataclasses import asdict,replace
import math,time
import numpy as np
import torch
from .config import RuntimeConfig,TrainConfig
from .model import Decoder
from .data import TokenDataset,BatchStream
from .training import configure_numerics,optimizer_for,train_step
from .validation import execution_check,inference_backend
from .backend import backend_receipt
from .compile_guard import compilation_guard

def choose(rows):
    good=[r for r in rows if r.get('status')=='complete' and r['peak_allocated_bytes']<26*2**30]
    if not good: raise RuntimeError('No qualified execution candidate')
    fastest=min(r['mean_step_seconds'] for r in good)
    return min((r for r in good if r['mean_step_seconds']<=1.01*fastest),
               key=lambda r:(r['peak_allocated_bytes'],r['runtime']['compiled'],r['runtime']['micro_batch']))

def measure(root,condition,runtime,*,state=None,warmup=10,steps=30,repeats=1,check=lambda:None,validate=False):
    configure_numerics(19,'cuda');torch.compiler.reset()
    config=condition.model_config();model=Decoder(config,condition.variant,19,runtime).cuda()
    if state is not None:model.load_state_dict(state)
    original={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    train=TrainConfig(variant=condition.variant,nominal_tokens=128*32768)
    data=TokenDataset(root/'data','train',128*32768)
    x,y,_=BatchStream(data,19,32)._read(0);x=x.token_ids.cuda();y=y.token_ids.cuda()
    torch.cuda.reset_peak_memory_stats();validation=None
    if validate:validation=execution_check(model,x[:runtime.micro_batch],y[:runtime.micro_batch],check)
    validation_peak=torch.cuda.max_memory_allocated() if validate else None
    torch.cuda.reset_peak_memory_stats()
    measurements=[];started=time.perf_counter()
    for repeat in range(repeats):
        model.load_state_dict(original);optimizer=optimizer_for(model,train,fused=True)
        for step in range(warmup):
            check()
            with compilation_guard(runtime.compiled and step==0):train_step(model,optimizer,x,y,train,step)
        torch.cuda.synchronize();durations=[]
        for step in range(steps):
            check();before=time.perf_counter();train_step(model,optimizer,x,y,train,warmup+step)
            torch.cuda.synchronize();durations.append(time.perf_counter()-before)
        measurements.append({'repeat':repeat,'step_seconds':durations,'mean_step_seconds':sum(durations)/len(durations)})
        del optimizer
    backend=backend_receipt(model,x[:runtime.micro_batch],y[:runtime.micro_batch])
    result={'status':'complete','condition':condition.key,'runtime':asdict(runtime),'warmup':warmup,'steps':steps,
            'repeats':measurements,'mean_step_seconds':sum(r['mean_step_seconds'] for r in measurements)/repeats,
            'budget_step_seconds':max(r['mean_step_seconds'] for r in measurements),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'backend':backend,'validation':validation,'wall_seconds':time.perf_counter()-started}
    result['validation_peak_allocated_bytes']=validation_peak
    if result['peak_allocated_bytes']>=26*2**30:raise torch.cuda.OutOfMemoryError('26 GiB allocated cap exceeded')
    return result

@torch.no_grad()
def inference_benchmark(model,data,*,check=lambda:None,warmup=3,repeats=10):
    from .training import eager_evaluation
    model.eval();device=model.embedding.weight.device;rows=[]
    with eager_evaluation(model):
        for batch in (1,8):
            ids=torch.as_tensor(np.stack([data.window(i)[0] for i in range(batch)]).astype(np.int64),device=device)
            for mode in ('prefill','decode'):
                samples=[];peak=0;kv=0
                for rep in range(warmup+repeats):
                    check()
                    if device.type=='cuda':torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
                    before=time.perf_counter()
                    if mode=='prefill':
                        out=model(ids,use_cache=True,return_logits=True);kv=out.cache.nbytes;del out
                    else:
                        out=model(ids[:,:896],use_cache=True,return_logits=True);cache=out.cache;del out
                        for token in range(896,1024):
                            out=model(ids[:,token:token+1],cache=cache,use_cache=True,return_logits=True);cache=out.cache;del out
                        kv=cache.nbytes;del cache
                    if device.type=='cuda':torch.cuda.synchronize();peak=max(peak,torch.cuda.max_memory_allocated())
                    elapsed=time.perf_counter()-before
                    if rep>=warmup:samples.append(elapsed)
                rows.append({'batch':batch,'mode':mode,'seconds':samples,'mean_seconds':sum(samples)/len(samples),
                             'peak_allocated_bytes':peak,'kv_bytes':kv})
    return {'execution':'eager','head_precision':'fp32','warmup':warmup,'repeats':repeats,'rows':rows}
