"""Production uses exactly the new qualified R7 runner, without model monkeypatches."""
from pathlib import Path
import os
import torch
from qstreams_attn_transfer_r7run import identity as base,state,training,numerical,freeze
from qstreams_attn_transfer_r7run.catalog import CONDITIONS

APPROVED=None
ENV_KEYS=('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF','PYTORCH_NO_CUDA_MEMORY_CACHING')
make_identity=base.make_identity
validate_identity=base.validate_identity
checkpoint=state.checkpoint
restore=state.restore
audit=numerical.audit
FORMAT='at1-r7-full-state-v1'


def manifest():
    files={p.name:base.file_sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}
    return {'files':files,'sha256':base.digest(files)}


def contract(index):
    if not 0<=index<6:raise ValueError('Invalid R7 condition')
    return {'condition':list(CONDITIONS[index]),'version':'r7p1-qualified-production-v1',
        'operations_source':manifest()['sha256'],'qualified_runner':base.source_manifest()['sha256'],
        'allocator':'native_default','allocator_overrides':{},'micro_batch':32,'compiled':False,
        'allocated_bytes':28*2**30,'reserved_bytes':30*2**30,'SA1_SA2_F1_inherited':False}


def require_environment(index):
    if not 0<=index<6:raise ValueError('Invalid R7 condition')
    if any(os.environ.get(k) not in (None,'') for k in ENV_KEYS):
        raise RuntimeError('R7 native default allocator must match qualification')


def environment_for(index, environment):
    if not 0<=index<6:raise ValueError('Invalid R7 condition')
    if any(environment.get(k) not in (None,'') for k in ENV_KEYS):
        raise RuntimeError('Unexpected parent allocator override')
    env=dict(environment)
    for k in ENV_KEYS:env.pop(k,None)
    return env


def build_model(identity,device='cpu'):
    if torch.device(device).type=='cuda':
        if not APPROVED or APPROVED!=identity['authorization']:
            raise RuntimeError('Explicit current production authorization required')
        require_environment(CONDITIONS.index((identity['intervention']['family'],identity['intervention']['mode'])))
    return state.build_model(identity,device)


def validate_freeze(value,identity,guard):
    freeze.validate_freeze(value,identity,guard)
    if value.get('production_manifest_sha256')!=manifest()['sha256']:
        raise RuntimeError('Production runtime source does not match freeze')


def training_function():
    # The outer runner validates source, authorization, data, phase and freeze.
    return training.run_training


def allocator_receipt():
    if not torch.cuda.is_initialized():return {'initialized':False}
    settings=torch.cuda.memory._snapshot().get('allocator_settings',{})
    backend=torch.cuda.memory.get_allocator_backend()
    if backend!='native' or settings.get('expandable_segments') is not False:
        raise RuntimeError('R7 actual allocator differs from the qualified native default')
    return {'initialized':True,'backend':backend,'settings':settings,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'memory_history_hooks_installed':False,'peak_reset_or_empty_cache_added':False}
