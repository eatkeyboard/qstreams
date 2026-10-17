"""Measure the future callback with resident model, gradients and AdamW slots.

Optimizer slots are synthetic nonzero sentinels with production shapes/dtypes.
They are not claimed to be recovered pilot moments. No optimizer step occurs.
"""
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from qstreams_v2_32.artifacts import atomic_json, file_hash, read_json
from qstreams_v2_32.config import TrainConfig
from qstreams_v2_32.diagnostics import mechanism
from qstreams_v2_32.training import optimizer_for, rng_state
from qstreams_v2_32_depth.collect import DepthSpec, isolated_copy
from qstreams_v2_32_depth.integration import augment_mechanism
from qstreams_v2_32_depth.evidence import verify_file


def fingerprint(value):
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,torch.Tensor):
            y=x.detach().cpu().contiguous()
            h.update(str((str(y.dtype),tuple(y.shape))).encode())
            h.update(y.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,np.ndarray):
            h.update(str((str(x.dtype),tuple(x.shape))).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=repr): add(k);add(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(type(x).__name__.encode())
            for part in x:add(part)
        else:h.update(repr(x).encode())
    add(value);return h.hexdigest()


def resident_optimizer(model):
    optimizer=optimizer_for(model,TrainConfig(variant=str(model.variant),lr=1e-3),
                            fused=model.embedding.weight.device.type=='cuda')
    total=0
    for p in model.parameters():
        # Exact parameter/gradient/moment shapes; no model or optimizer update.
        p.grad=torch.full_like(p,1e-4)
        device=p.device if p.device.type=='cuda' else torch.device('cpu')
        optimizer.state[p]={'step':torch.tensor(8.,device=device),
                            'exp_avg':torch.full_like(p,1e-3),
                            'exp_avg_sq':torch.full_like(p,1e-5)}
        total+=sum(t.numel()*t.element_size() for t in optimizer.state[p].values())
    return optimizer,{'optimizer_bytes':total,
        'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),
        'gradient_bytes':sum(p.grad.numel()*p.grad.element_size() for p in model.parameters()),
        'moment_provenance':'synthetic nonzero sentinels, production AdamW layout; not original pilot optimizer history',
        'optimizer_updates':0,'compiled_training_workspace_included':False}


def state_signature(model,optimizer):
    return {'parameters_and_buffers':fingerprint(model.state_dict()),
            'gradients':fingerprint({n:p.grad for n,p in model.named_parameters()}),
            'optimizer':fingerprint(optimizer.state_dict()),'rng':fingerprint(rng_state()),
            'training':model.training,'requires_grad':[p.requires_grad for p in model.parameters()],
            'compiled_objects':[id(model._compiled_hidden),id(model._compiled_inference)],
            'compiled_shapes':repr(model._compiled_shapes),
            'gate_mode':model.gate_mode,'gate_constants':fingerprint(model.gate_constants)}


def training_callback(data,*,check=lambda:None,snapshot_kind='formal_training',spec=DepthSpec()):
    """Explicit callback argument for a future authorized worker; no monkey patch."""
    combined=augment_mechanism(mechanism,snapshot_kind=snapshot_kind,spec=spec,check=check)
    def callback(model,path,fraction):
        return combined(model,data,path,fraction)
    return callback


def uninstrumented_reference(source,data,spec,check):
    rows=[];device=source.embedding.weight.device
    with isolated_copy(source) as model:
        for window in spec.windows:
            check();emb=[]
            def keep(module,args,output):
                output.requires_grad_(True);emb.append(output);return output
            hook=model.embedding.register_forward_hook(keep)
            try:
                x,y=data.window(window)
                x=torch.as_tensor(np.asarray(x,dtype=np.int64),device=device)[None]
                y=torch.as_tensor(np.asarray(y,dtype=np.int64),device=device)[None]
                ce=model.loss(x,y).ce
                g,=torch.autograd.grad(ce,emb[0])
                if not bool(torch.isfinite(ce)) or not bool(torch.isfinite(g).all()):
                    raise FloatingPointError('Nonfinite uninstrumented depth reference')
                rows.append({'dev_window':window,'ce':float(ce.detach()),'embedding_gradient_l2':float(g.detach().norm())})
            finally:hook.remove()
    return rows


def compare_reference(reference,detail,precision):
    rtol,atol=(1e-7,1e-9) if precision=='fp64' else (1e-4,1e-5)
    if len(reference)!=len(detail['windows']):raise RuntimeError('Diagnostic reference window count changed')
    metrics=[]
    for ref,row in zip(reference,detail['windows']):
        if ref['dev_window']!=row['dev_window']:raise RuntimeError('Diagnostic window order changed')
        for label,a,b in [('ce',row['ce_mean_nat_per_token'],ref['ce']),
                          ('embedding_gradient_l2',row['embedding_gradient']['l2_total'],ref['embedding_gradient_l2'])]:
            ok=math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol+rtol*abs(b)
            metrics.append({'window':row['dev_window'],'quantity':label,'observed':a,'reference':b,
                            'absolute_error':abs(a-b),'limit':atol+rtol*abs(b),'passed':ok})
    return {'status':'passed' if all(x['passed'] for x in metrics) else 'failed',
            'rtol':rtol,'atol':atol,'metrics':metrics,
            'scope':'same-precision uninstrumented eager full-window CE and embedding activation gradient norm; not FP64 model qualification'}


def measure(model,data,directory,*,check=lambda:None,spec=DepthSpec(),repeats=3):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    if data.split!='dev' or repeats<1:raise ValueError('Read-only dev measurement required')
    is_cuda=model.embedding.weight.device.type=='cuda'
    sync=lambda:torch.cuda.synchronize() if is_cuda else None
    model.train();optimizer,resident=resident_optimizer(model)
    reference=uninstrumented_reference(model,data,spec,check)
    atomic_json(directory/'reference.json',reference)
    callback=training_callback(data,check=check,snapshot_kind='selected_development',spec=spec)
    rows=[]
    for rep in range(repeats):
        check();gc.collect()
        if is_cuda:torch.cuda.empty_cache()
        before=state_signature(model,optimizer);sync()
        baseline=torch.cuda.memory_allocated() if is_cuda else None
        if is_cuda:torch.cuda.reset_peak_memory_stats()
        path=directory/f'repeat-{rep}.json';started=time.perf_counter()
        combined=callback(model,path,1.)
        sync();wall=time.perf_counter()-started
        peak=torch.cuda.max_memory_allocated() if is_cuda else None
        reserved=torch.cuda.max_memory_reserved() if is_cuda else None
        after=state_signature(model,optimizer)
        atomic_json(directory/f'preservation-{rep}.json',{'before':before,'after':after,'passed':before==after})
        if before!=after:raise RuntimeError('Depth callback changed source model/gradients/optimizer/RNG/runtime')
        detail_path=path.with_suffix('.depth.json');detail=read_json(detail_path)
        correctness=compare_reference(reference,detail,model.runtime.precision)
        atomic_json(directory/f'correctness-{rep}.json',correctness)
        if correctness['status']!='passed':raise RuntimeError('Depth helper differs from uninstrumented eager reference')
        arithmetic=verify_file(detail_path)
        if is_cuda and peak>=26*2**30:raise RuntimeError('Depth callback exceeds resident allocated-memory limit')
        row={'repeat':rep,'wall_seconds':wall,'combined_callback':combined,
             'allocated_before_bytes':baseline,'peak_allocated_bytes':peak,'peak_reserved_bytes':reserved,
             'base_bytes':path.stat().st_size,'depth_bytes':detail_path.stat().st_size,
             'base_sha256':file_hash(path),'depth_sha256':file_hash(detail_path),
             'correctness':correctness,'independent_arithmetic':arithmetic,'state_preserved':True}
        atomic_json(directory/f'measurement-{rep}.json',row);rows.append(row)
    result={'status':'complete','measurement_kind':'selected_development, not formal-training timepoints',
        'repeats':repeats,'rows':rows,'resident_state':resident,
        'budget_callback_seconds':max(r['wall_seconds'] for r in rows),
        'mean_callback_seconds':math.fsum(r['wall_seconds'] for r in rows)/repeats,
        'peak_allocated_bytes':max(r['peak_allocated_bytes'] for r in rows) if is_cuda else None,
        'max_output_bytes':max(r['base_bytes']+r['depth_bytes'] for r in rows),
        'gpu_measured':is_cuda,'formal_training_authorized':False,'parameter_updates':False}
    atomic_json(directory/'result.json',result);return result
