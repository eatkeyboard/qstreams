"""Bind the process allocator to identities and full-state recovery."""
from contextvars import ContextVar
from pathlib import Path
import copy
import os
import torch
from qstreams_attn_transfer_s45mr2_run import runtime as previous
from qstreams_attn_transfer_supplement_run import identity as base_id, numerical

APPROVED = ContextVar('validated_mr3_authorization', default=None)
MR2_SOURCE = 'f79589ea89ee72bc53fcf103cc9d210abd38c4f2a5e9c2b2c2749f1df3db0e84'
CONFIG = 'backend:native,expandable_segments:True'
FORMAT = 'at1-s45mr3-allocator-full-state-v1'
ENV_KEYS = ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF', 'PYTORCH_NO_CUDA_MEMORY_CACHING')

def manifest():
    files = {p.name:base_id.file_sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}
    return {'files':files,'sha256':base_id.digest(files)}

def policy():
    if previous.manifest()['sha256'] != MR2_SOURCE:
        raise RuntimeError('Frozen MR2 execution source changed')
    return {'version':'s45mr3-expandable-native-v1','source':manifest()['sha256'],'MR2_source':MR2_SOURCE,
        'family':'ATTNRES_FULL','mode':'baseline','allocator_environment':{'PYTORCH_CUDA_ALLOC_CONF':CONFIG},
        'other14_environment':'unchanged absent allocator overrides','micro_batch':32,
        'allocated_bytes':28*2**30,'reserved_bytes':30*2**30,'reset_peaks_or_empty_cache_to_bypass_guard':False}

def environment_for(index, environment):
    if not 0 <= index < 15: raise ValueError('Invalid condition')
    env = dict(environment)
    # Parent must have the original, unset overrides. Do not silently discard
    # a possibly inherited allocator configuration on the fourteen reused jobs.
    if any(env.get(k) not in (None, '') for k in ENV_KEYS):
        raise RuntimeError('Unexpected parent allocator override')
    for key in ENV_KEYS: env.pop(key, None)
    if index == 7: env['PYTORCH_CUDA_ALLOC_CONF'] = CONFIG
    return env

def require_environment(index):
    expected = CONFIG if index == 7 else None
    actual = {key:os.environ.get(key) or None for key in ENV_KEYS}
    if actual != {ENV_KEYS[0]:expected,ENV_KEYS[1]:None,ENV_KEYS[2]:None}:
        raise RuntimeError('Allocator environment differs from exact condition identity')
    return actual

def make_identity(*args, **kwargs):
    value = previous.make_identity(*args, **kwargs)
    value['execution_allocator'] = policy()
    value['sha256'] = base_id.digest({k:v for k,v in value.items() if k != 'sha256'})
    return value

def inner_identity(value):
    if (value.get('sha256') != base_id.digest({k:v for k,v in value.items() if k != 'sha256'}) or
            value.get('execution_allocator') != policy()):
        raise RuntimeError('MR3 allocator identity changed')
    inner = {k:v for k,v in value.items() if k not in ('sha256','execution_allocator')}
    inner['sha256'] = base_id.digest(inner); previous.inner_identity(inner)
    return inner

def build_model(identity, device='cpu'):
    inner = inner_identity(identity)
    if torch.device(device).type != 'cpu':
        require_environment(7)
        if not APPROVED.get() or APPROVED.get() != identity['authorization']:
            raise RuntimeError('GPU requires current validated MR3 approval')
        previous.APPROVED.set(APPROVED.get())
    model = previous.build_model(inner,device)
    model._s45mr3_allocator = policy()
    return model

def checkpoint(model, optimizer, stream, identity, *args, **kwargs):
    if getattr(model,'_s45mr3_allocator',None) != policy(): raise RuntimeError('Unbound MR3 model')
    value = previous.checkpoint(model,optimizer,stream,inner_identity(identity),*args,**kwargs)
    return {**value,'identity':copy.deepcopy(identity),'format':FORMAT}

def restore(value, model, optimizer, stream, identity):
    if (value.get('format') != FORMAT or value.get('identity') != identity or
            getattr(model,'_s45mr3_allocator',None) != policy()):
        raise RuntimeError('MR3 restore refuses old or different allocator identity')
    inner = inner_identity(identity)
    return previous.restore({**value,'identity':inner,'format':previous.FORMAT},model,optimizer,stream,inner)

def private_copy(model, **kwargs):
    if getattr(model,'_s45mr3_allocator',None) != policy(): raise RuntimeError('Unbound MR3 private copy')
    if model.embedding.weight.is_cuda: require_environment(7)
    other = previous.private_copy(model,**kwargs); other._s45mr3_allocator = policy()
    return other

audit = previous.prior.bind_function(numerical.audit, _copy_model=private_copy,
                                     _inference_checks=previous.prior.inference_checks)
memory_check = previous.memory_check

def allocator_receipt(require_expandable=True):
    """Allocator metadata only, no memory-history hooks or tensor contents."""
    if not torch.cuda.is_initialized(): return {'initialized':False}
    snapshot = torch.cuda.memory._snapshot()
    settings = snapshot.get('allocator_settings', {})
    segments = []
    for segment in snapshot['segments']:
        blocks = {}
        for block in segment['blocks']:
            state = block['state']; blocks[state] = blocks.get(state,0)+block['size']
        segments.append({k:segment[k] for k in ('device','total_size','allocated_size','active_size','is_expandable') if k in segment})
        segments[-1]['block_bytes_by_state'] = blocks
    backend = torch.cuda.memory.get_allocator_backend()
    if require_expandable and (backend != 'native' or settings.get('expandable_segments') is not True):
        raise RuntimeError('Requested native expandable allocator was not observed')
    return {'initialized':True,'backend':backend,'settings':settings,'segments':segments,
        'stats':dict(torch.cuda.memory_stats()),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'current_allocated_bytes':torch.cuda.memory_allocated(),
        'current_reserved_bytes':torch.cuda.memory_reserved(),'environment':{k:os.environ.get(k) for k in ENV_KEYS},
        'memory_history_hooks_installed':False,'peak_reset_or_empty_cache_added':False}
