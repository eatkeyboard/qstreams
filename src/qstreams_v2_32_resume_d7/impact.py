"""One bounded mHC observation; official checkpoints and optimizer states are immutable."""
from copy import deepcopy
from dataclasses import replace
import gc
import math
import time
import numpy as np
import torch
from qstreams_v2_32.artifacts import Ledger, atomic_json, read_json
from qstreams_v2_32.config import BY_KEY, RuntimeConfig, TrainConfig, protocol
from qstreams_v2_32.data import BatchStream, TokenDataset
from qstreams_v2_32.model import Decoder
from qstreams_v2_32.operations import checkpoint, validate_checkpoint_identity
from qstreams_v2_32.training import configure_numerics, optimizer_for
from qstreams_v2_32.numerical_helpers import gradient_errors
from qstreams_v2_32_logging.evidence import record
from qstreams_v2_32_resume_d6.policy import reclassify
from qstreams_v2_32_resume_d6.impact import vector_comparison, collected_gradients, probe_ce
from .observation import execution_observation
from .policy import POLICY


class DiagnosticTimeout(TimeoutError):
    pass


def parameter_copy(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters()}


def update(model, optimizer, before):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True, error_if_nonfinite=True)
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite diagnostic updated parameter')
    change = {n:p.detach().cpu().double()-before[n].double() for n,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    return change, float(norm)


def optimizer_fingerprint(optimizer):
    from hashlib import sha256
    h=sha256(); count=0; nonzero=0
    for key, state in sorted(optimizer.state_dict()['state'].items()):
        h.update(str(key).encode())
        for name, value in sorted(state.items()):
            h.update(name.encode())
            if torch.is_tensor(value):
                a=value.detach().cpu().contiguous(); h.update(a.numpy().tobytes())
                count += a.numel(); nonzero += int(torch.count_nonzero(a))
            else: h.update(repr(value).encode())
    return {'sha256': h.hexdigest(), 'elements': count, 'nonzero_elements': nonzero}


def dispatch_impact(root, args):
    spec=POLICY['diagnostic']; condition=BY_KEY[args['condition']]
    if condition.key != spec['condition']: raise ValueError('Only the registered mHC observation is authorized')
    started=time.monotonic(); ledger=Ledger(root)
    def check():
        ledger.check()
        if time.monotonic()-started >= spec['wall_cap_seconds']:
            raise DiagnosticTimeout('D7 diagnostic reached its fixed one-hour wall cap')
    configure_numerics(19, 'cuda'); check()
    state=checkpoint(root, args['checkpoint']); validate_checkpoint_identity(root, state, condition, 19)
    runtime=RuntimeConfig(**args['runtime'])
    if not runtime.compiled or runtime.micro_batch != 16: raise ValueError('Expected fixed mHC compile/micro16 candidate')
    source_sha=read_json((root/args['checkpoint']).with_suffix('.sha256.json'))['sha256']
    train=TokenDataset(root/'data', 'train', spec['training_prefix_targets'])
    stream=BatchStream(train, 19, spec['effective_batch'])
    model=Decoder(condition.model_config(), condition.variant, 19, runtime).cuda(); model.load_state_dict(state['model'])
    static=[]
    receipt=root/args['receipt']; progress=receipt.with_name('progress.json')
    for batch in spec['static_batch_indices']:
        check(); x,y,meta=stream._read(batch)
        record('d7_static_observation_start', batch=batch, order_hash=stream.order_hash, windows=meta.window_ids.tolist())
        row=execution_observation(model, x.token_ids[:16].cuda(), y.token_ids[:16].cuda(), check)
        static.append({'batch_index':batch, 'window_ids':meta.window_ids[:16].tolist(), 'validation':row})
        atomic_json(progress, {'status':'observing', 'static_checks':static, 'checkpoint_sha256':source_sha,
                              'elapsed_seconds':time.monotonic()-started, 'official_weights_modified':False})
    model.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
    reference=Decoder(condition.model_config(), condition.variant, 19, replace(runtime,compiled=False)).cuda()
    reference.load_state_dict(state['model']); del state
    config=TrainConfig(variant=condition.variant, lr=spec['lr'])
    eager_opt=optimizer_for(reference, config, fused=True)
    warmup=[]
    for batch in spec['common_eager_warmup_batch_indices']:
        check(); x,y,meta=stream._read(batch); before=parameter_copy(reference)
        grads, ce=collected_gradients(reference, x.token_ids.cuda(), y.token_ids.cuda(), check)
        del grads
        changes, norm=update(reference,eager_opt,before); del changes,before
        warmup.append({'batch_index':batch,'window_ids':meta.window_ids.tolist(),'CE':ce,'clip_norm':norm})
        record('d7_common_eager_warmup', **warmup[-1])
    common=parameter_copy(reference); model.load_state_dict(reference.state_dict())
    if any(not torch.equal(p,dict(reference.named_parameters())[n]) for n,p in model.named_parameters()):
        raise RuntimeError('Diagnostic model states differ at the fork')
    compiled_opt=optimizer_for(model, config, fused=True)
    compiled_opt.load_state_dict(deepcopy(eager_opt.state_dict()))
    eager_identity=optimizer_fingerprint(eager_opt); compiled_identity=optimizer_fingerprint(compiled_opt)
    if eager_identity != compiled_identity or eager_identity['nonzero_elements'] == 0:
        raise RuntimeError('Paired copies do not share the same nonzero AdamW state')
    # The copied states must not alias, or the first update would mutate the second path.
    for a,b in zip(compiled_opt.state.values(),eager_opt.state.values()):
        for key in ('exp_avg','exp_avg_sq'):
            if a[key].data_ptr()==b[key].data_ptr(): raise RuntimeError('Paired AdamW histories alias')
    dev=TokenDataset(root/'data','dev',(max(spec['dev_window_indices'])+1)*1024)
    comparisons=[]; steps=[]
    def score(step):
        a=probe_ce(model,dev,spec['dev_window_indices'],check)
        b=probe_ce(reference,dev,spec['dev_window_indices'],check)
        delta=np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64)
        row={'step':step,'window_ids':spec['dev_window_indices'],'compiled_trajectory_eager_scoring':a,
             'eager_trajectory_eager_scoring':b,'signed_difference':delta.tolist(),
             'mean_signed_difference':float(delta.mean()),'mean_absolute_difference':float(np.abs(delta).mean()),
             'max_absolute_difference':float(np.abs(delta).max())}
        comparisons.append(row);record('d7_dev_comparison', **row)
    score(0)
    settings=protocol()['audits']
    for step,batch in enumerate(spec['paired_batch_indices'],1):
        check(); x,y,meta=stream._read(batch); x=x.token_ids.cuda(); y=y.token_ids.cuda()
        before_a=parameter_copy(model); before_b=parameter_copy(reference)
        a,ce_a=collected_gradients(model,x,y,check); b,ce_b=collected_gradients(reference,x,y,check)
        metrics=gradient_errors(a,b,settings['gpu_bf16'],settings['cpu_fp32']); amended=reclassify(metrics)
        del a,b
        ua,na=update(model,compiled_opt,before_a); ub,nb=update(reference,eager_opt,before_b)
        updates=vector_comparison(ua,ub);del ua,ub,before_a,before_b
        row={'step':step,'batch_index':batch,'window_ids':meta.window_ids.tolist(),
             'compiled_CE':ce_a,'eager_CE':ce_b,'clip_norm':{'compiled':na,'eager':nb},
             'gradient_original':metrics,'gradient_D6':amended,'updates':updates,
             'same_state_gradient_comparison':step==1,
             'interpretation':'After the first step, parameter states differ; gradient differences are trajectory observations, not same-state backend admission tests.'}
        steps.append(row); record('d7_paired_update', **row)
        if step in spec['score_after_steps']: score(step)
        atomic_json(progress,{'status':'observing','static_checks':static,'common_warmup':warmup,
            'paired_steps':steps,'dev_comparisons':comparisons,'checkpoint_sha256':source_sha,
            'elapsed_seconds':time.monotonic()-started,'official_weights_modified':False})
    cumulative_a={n:p.detach().cpu().double()-common[n].double() for n,p in model.named_parameters()}
    cumulative_b={n:p.detach().cpu().double()-common[n].double() for n,p in reference.named_parameters()}
    result={'status':'complete','policy':POLICY,'checkpoint_sha256':source_sha,'static_checks':static,
        'common_warmup':warmup,'common_optimizer':eager_identity,'common_model_identical_at_fork':True,
        'paired_steps':steps,'dev_comparisons':comparisons,'order_hash':stream.order_hash,
        'final_cumulative_updates':vector_comparison(cumulative_a,cumulative_b),
        'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'optimizer_history':'Eight diagnostic eager warmup steps; not the pilot original optimizer history.',
        'harm_conclusion':'Bounded local trajectory evidence only; no long-run harmlessness or compiler-correctness claim.',
        'checkpoint_modified':False,'formal_training':False}
    atomic_json(receipt,result);record('d7_impact_complete', seconds=result['seconds'])
    return result
