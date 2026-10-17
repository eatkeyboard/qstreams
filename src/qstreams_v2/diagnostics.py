"""Fixed eight-window descriptive diagnostics; no interpretation from attention alone."""
import math
import time
import numpy as np
import torch
from .artifacts import atomic_json

def summary(x):
    x=x.detach().double()
    return {'mean':float(x.mean()),'std':float(x.std(unbiased=False)),
            'min':float(x.min()),'max':float(x.max())}

@torch.no_grad()
def mechanism(model,data,path,fraction):
    started=time.perf_counter();training=model.training;model.eval();rows=[]
    device=model.embedding.weight.device
    for window in range(8):
        ids=torch.as_tensor(data.window(window)[0].astype(np.int64),device=device)[None]
        out=model(ids,trace=True)
        layers=[]
        for index,t in enumerate(out.traces):
            h=t['streams_before'].float();after=t['streams_after'].float()
            normalized=torch.nn.functional.normalize(after,dim=-1,eps=1e-20)
            similarities=(normalized@normalized.transpose(-1,-2)).mean((0,1))
            norm=h.norm(dim=-1).clamp_min(1e-20)
            if model.spec.family=='mudd':norm=norm[...,:1]
            q,k=t['rotated_q'].float(),t['visible_k'].float()
            scores=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])
            mask=torch.ones(scores.shape[-2:],device=device,dtype=torch.bool).tril()
            probabilities=scores.masked_fill(~mask,-torch.inf).softmax(-1)
            entropy=-(probabilities*probabilities.clamp_min(1e-30).log()).sum(-1)
            row={'layer':index,'stream_cosines':similarities.cpu().tolist(),
                 'attention_update_over_residual':(t['attention_updates'].float().norm(dim=-1)/norm).mean((0,1)).tolist(),
                 'ffn_update_over_residual':(t['ffn_updates'].float().norm(dim=-1)/norm).mean((0,1)).tolist(),
                 'ffn_output_norm':t['ffn_outputs'].float().norm(dim=-1).mean((0,1)).tolist(),
                 'attention_entropy':summary(entropy),'side_writes_active':t['side_writes_active']}
            for name in ('attention_controller','ffn_controller'):
                if name in t:
                    row[name]={k:{'summary':summary(v),'coordinate_means':v.double().mean((0,1)).cpu().tolist()}
                               for k,v in t[name].items()}
                    if 'mix' in t[name]:
                        mix=t[name]['mix'].double()
                        row[name]['finite_sinkhorn_deviation']={'max_row_sum_error':float((mix.sum(-1)-1).abs().max()),
                                                               'max_column_sum_error':float((mix.sum(-2)-1).abs().max())}
            if 'broadcast_gates' in t:
                g=t['broadcast_gates'].double().flatten(0,1)
                row['broadcast_gates']={'roles':['Q','K','V'],'mean':g.mean(0).tolist(),
                    'std_across_tokens':g.std(0,unbiased=False).tolist(),
                    'quantiles':torch.quantile(g,torch.tensor([0.,.01,.1,.5,.9,.99,1.],device=g.device,dtype=g.dtype),dim=0).tolist(),
                    'below_0_05':(g<.05).double().mean(0).tolist(),'above_1_95':(g>1.95).double().mean(0).tolist()}
            layers.append(row)
        rows.append({'dev_window':window,'layers':layers});del out
    model.train(training)
    if device.type=='cuda':torch.cuda.synchronize()
    result={'variant':str(model.variant),'fraction':fraction,'windows':rows,
            'stream_order':['main','Q','K','V'] if model.spec.family in ('role','mudd') else
                           (['single'] if model.spec.family=='single' else ['stream0','stream1','stream2','stream3']),
            'interpretation':'Descriptive diagnostics, not standalone mechanism evidence',
            'seconds':time.perf_counter()-started}
    atomic_json(path,result);return result

@torch.no_grad()
def gate_diagnostic(model,data,path,*,check=lambda:None):
    if str(model.variant)!='F_G_bal':raise ValueError('Only the fixed gated-broadcast condition is applicable')
    from .training import eager_evaluation
    model.eval();device=model.embedding.weight.device;started=time.perf_counter()
    original_mode,original_constants=model.gate_mode,model.gate_constants
    try:
        with eager_evaluation(model):
            model.gate_mode='dynamic';means=[]
            for window in range(8):
                check();ids=torch.as_tensor(data.window(window)[0].astype(np.int64),device=device)[None]
                out=model(ids,trace=True)
                means.append(torch.stack([r['broadcast_gates'].double().mean((0,1)) for r in out.traces[:-1]]))
            constants=torch.stack(means).mean(0);model.gate_constants=constants.to(device=device,dtype=model.embedding.weight.dtype)
            rows={}
            for mode in ('dynamic','constant','one'):
                model.gate_mode=mode;values=[]
                for window in range(16,272):
                    check();x,y=data.window(window)
                    x=torch.as_tensor(x.astype(np.int64),device=device)[None]
                    y=torch.as_tensor(y.astype(np.int64),device=device)[None]
                    value=float(model.loss(x,y).ce)
                    if not math.isfinite(value):raise FloatingPointError('Nonfinite gate diagnostic')
                    values.append(value)
                rows[mode]={'CE_each_window':values,'CE':sum(values)/len(values)}
            for row in rows.values():row['delta_CE_vs_dynamic']=row['CE']-rows['dynamic']['CE']
            result={'status':'complete','fit_windows':list(range(8)),'evaluation_windows':list(range(16,272)),
                    'constant_gates':constants.cpu().tolist(),'rows':rows,'seconds':time.perf_counter()-started,
                    'interpretation':'Post-training intervention only; no static-gate-from-scratch equivalence claim'}
            atomic_json(path,result);return result
    finally:model.gate_mode,model.gate_constants=original_mode,original_constants
