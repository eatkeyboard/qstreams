"""Small, preregistered local sensitivity probe; checkpoints are never written back."""
from dataclasses import replace
import math
import time
import numpy as np
import torch
from qstreams_v2_32.artifacts import Ledger, atomic_json, read_json
from qstreams_v2_32.config import BY_KEY, RuntimeConfig, TrainConfig, protocol
from qstreams_v2_32.data import BatchStream, TokenDataset
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.operations import checkpoint, validate_checkpoint_identity
from qstreams_v2_32.training import configure_numerics, eager_evaluation, optimizer_for
from qstreams_v2_32.numerical_helpers import gradient_errors
from qstreams_v2_32_logging.evidence import record
from qstreams_v2_32.compile_guard import compilation_guard
from .policy import POLICY, reclassify
from .validation import execution_check


def vector_comparison(actual, reference):
    rows = {}; squared_delta = squared_reference = 0.
    for n, a in actual.items():
        r = reference[n]
        if a.shape != r.shape or not torch.isfinite(a).all() or not torch.isfinite(r).all():
            raise FloatingPointError('Nonfinite or mismatched update: '+n)
        a = a.double(); r = r.double(); delta = float((a-r).norm()); norm = float(r.norm())
        dot = float((a*r).sum()); anorm = float(a.norm())
        row = {'elements':r.numel(), 'delta_norm':delta, 'reference_norm':norm, 'actual_norm':anorm,
               'dot':dot, 'relative':delta/max(norm,1e-30),
               'cosine':dot/(anorm*norm) if anorm*norm else None,
               'sign_disagreements':int(((a*r)<0).sum())}
        if r.numel() <= 32:
            row.update(actual=a.flatten().tolist(), reference=r.flatten().tolist())
        rows[n] = row; squared_delta += delta*delta; squared_reference += norm*norm
    return {'parameters':rows, 'whole_relative_l2':math.sqrt(squared_delta)/max(math.sqrt(squared_reference),1e-30),
            'whole_delta_norm':math.sqrt(squared_delta), 'whole_reference_norm':math.sqrt(squared_reference)}


def collected_gradients(model, x, y, check):
    model.train(); model.zero_grad(set_to_none=True); losses=[]
    for start in range(0,len(x),model.runtime.micro_batch):
        check()
        with compilation_guard(model.runtime.compiled):
            loss=model.loss(x[start:start+model.runtime.micro_batch],y[start:start+model.runtime.micro_batch]).loss
            (loss*(model.runtime.micro_batch/len(x))).backward()
        losses.append(float(loss.detach()))
    g={}
    for n,p in model.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all(): raise FloatingPointError('Bad diagnostic gradient: '+n)
        g[n]=p.grad.detach().cpu().clone()
    if not all(math.isfinite(v) for v in losses): raise FloatingPointError('Nonfinite diagnostic CE')
    return g, float(np.mean(losses))


def fresh_update(model, original, config):
    optimizer=optimizer_for(model,config,fused=model.embedding.weight.device.type=='cuda')
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True,error_if_nonfinite=True)
    optimizer.step(); del optimizer
    updates={n:(p.detach().cpu().double()-original[n].double()) for n,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    return updates,float(norm)


@torch.no_grad()
def probe_ce(model, data, indices, check):
    values=[];model.eval()
    with eager_evaluation(model):
        for i in indices:
            check();x,y=data.window(i)
            x=torch.tensor(x.astype(np.int64),device=model.embedding.weight.device).unsqueeze(0)
            y=torch.tensor(y.astype(np.int64),device=x.device).unsqueeze(0)
            values.append(float(model.loss(x,y).loss))
    if not all(math.isfinite(v) for v in values):raise FloatingPointError('Nonfinite diagnostic dev CE')
    return values


def dispatch_impact(root,args):
    spec=POLICY['diagnostic'];condition=BY_KEY[args['condition']]
    if condition.key not in spec['conditions']:raise ValueError('Unregistered impact condition')
    started=time.monotonic();ledger=Ledger(root)
    def check():
        ledger.check()
        if time.monotonic()-started>spec['wall_cap_seconds_per_condition']:
            raise RuntimeError('Bounded D6 sensitivity probe exceeded its 900-second cap')
    configure_numerics(19,'cuda');check()
    state=checkpoint(root,args['checkpoint']);validate_checkpoint_identity(root,state,condition,19)
    runtime=RuntimeConfig(**args['runtime'])
    if not runtime.compiled:raise ValueError('Readmission probe requires a compiled candidate')
    original=state['model']
    model=Decoder(condition.model_config(),condition.variant,19,runtime).cuda();model.load_state_dict(original)
    train=TokenDataset(root/'data','train',spec['training_prefix_targets'])
    stream=BatchStream(train,19,32);checks=[]
    for index in spec['extra_validation_batch_indices']:
        x,y,meta=stream._read(index)
        record('d6_extra_batch_start',batch_index=index,window_ids=meta.window_ids.tolist(),order_hash=stream.order_hash)
        measured=execution_check(model,x.token_ids[:runtime.micro_batch].cuda(),y.token_ids[:runtime.micro_batch].cuda(),check)
        checks.append({'batch_index':index,'window_ids':meta.window_ids[:runtime.micro_batch].tolist(),'validation':measured})
    # One update from the same saved parameters with freshly zeroed AdamW moments.
    # The pilot is model-only: this is explicitly NOT its true next optimizer step.
    reference=Decoder(condition.model_config(),condition.variant,19,replace(runtime,compiled=False)).cuda()
    reference.load_state_dict(original);model.load_state_dict(original)
    dev=TokenDataset(root/'data','dev',(max(spec['dev_window_indices'])+1)*1024)
    before=probe_ce(reference,dev,spec['dev_window_indices'],check)
    x,y,meta=stream._read(spec['update_batch_index']);x=x.token_ids.cuda();y=y.token_ids.cuda()
    actual,loss_a=collected_gradients(model,x,y,check)
    expected,loss_r=collected_gradients(reference,x,y,check)
    limits=protocol()['audits']
    gradients=gradient_errors(actual,expected,limits['gpu_bf16'],limits['cpu_fp32'])
    amended=reclassify(gradients)
    record('d6_update_gradient',original=gradients,amended=amended)
    if not amended['passed']:
        from .validation import ExplainedRejection
        raise ExplainedRejection('Fixed full-batch update gradient exceeds D6 execution gate','gradient_vs_eager')
    raw_small={n:{'compiled':actual[n].flatten().tolist(),'eager':expected[n].flatten().tolist()}
               for n in expected if expected[n].numel()<=32}
    del actual,expected
    config=TrainConfig(variant=condition.variant,lr=.001)
    upd_a,norm_a=fresh_update(model,original,config);upd_r,norm_r=fresh_update(reference,original,config)
    updates=vector_comparison(upd_a,upd_r);del upd_a,upd_r
    after_a=probe_ce(model,dev,spec['dev_window_indices'],check)
    after_r=probe_ce(reference,dev,spec['dev_window_indices'],check)
    differences=np.asarray(after_a,dtype=np.float64)-np.asarray(after_r,dtype=np.float64)
    result={'status':'complete','policy':POLICY,'checkpoint_sha256':read_json((root/args['checkpoint']).with_suffix('.sha256.json'))['sha256'],
            'extra_batches':checks,'update_window_ids':meta.window_ids.tolist(),'order_hash':stream.order_hash,
            'gradient_original':gradients,'gradient_amended':reclassify(gradients),'small_gradients':raw_small,
            'training_CE':{'compiled':loss_a,'eager':loss_r},'clip_norm':{'compiled':norm_a,'eager':norm_r},
            'updates':updates,'dev':{'window_ids':spec['dev_window_indices'],'before':before,'compiled_update':after_a,'eager_update':after_r,
                                   'signed_difference':differences.tolist(),'mean_signed':float(differences.mean()),
                                   'mean_absolute':float(np.abs(differences).mean()),'max_absolute':float(np.abs(differences).max())},
            'harm_conclusion':'Not a long-run harm verdict; one update and eight fixed dev windows only.',
            'optimizer_state':'fresh_zero_moments_not_restored_pilot','checkpoint_modified':False,'seconds':time.monotonic()-started}
    atomic_json(root/args['receipt'],result);record('d6_impact_complete',seconds=result['seconds'],dev=result['dev'])
    return result
