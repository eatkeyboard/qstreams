"""Production binding around the exact qualified base/MR1/MR3 execution paths."""
from pathlib import Path
import copy
import torch
from qstreams_attn_transfer_supplement_run import identity as base, state, training, numerical, freeze
from qstreams_attn_transfer_supplement_run.catalog import CONDITIONS
from qstreams_attn_transfer_s45mr1 import runtime as mr1
from qstreams_attn_transfer_s45mr3 import runtime as mr3

FORMAT='at1-s45p1-full-state-v1'
APPROVED=None

def manifest():
    files={p.name:base.file_sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}
    return {'files':files,'sha256':base.digest(files)}

def condition_index(family,mode):return CONDITIONS.index((family,mode))

def adapter(index):return mr3 if index==7 else mr1 if index==4 else state

def contract(index):
    return {'version':'s45p1-qualified-production-v1','operations_source':manifest()['sha256'],
        'qualified_adapter':'MR3' if index==7 else 'MR1' if index==4 else 'base93',
        'MR1_source':mr1.manifest()['sha256'],'MR3_source':mr3.manifest()['sha256'],
        'allocator_overrides':{'PYTORCH_CUDA_ALLOC_CONF':mr3.CONFIG} if index==7 else {},
        'allocated_bytes':28*2**30,'reserved_bytes':30*2**30,'numerical_amendment_inherited':False}

def make_identity(family,mode,*args,**kwargs):
    idx=condition_index(family,mode)
    maker=mr3.make_identity if idx==7 else mr1.make_identity if idx==4 else base.make_identity
    value=maker(family,mode,*args,**kwargs)
    value['production_execution']=contract(idx)
    value['sha256']=base.digest({k:v for k,v in value.items() if k!='sha256'})
    return value

def inner_identity(identity):
    idx=condition_index(identity['intervention']['family'],identity['intervention']['mode'])
    if (identity.get('sha256')!=base.digest({k:v for k,v in identity.items() if k!='sha256'}) or
        identity.get('production_execution')!=contract(idx)):
        raise RuntimeError('S45 production execution identity changed')
    inner={k:v for k,v in identity.items() if k not in ('sha256','production_execution')}
    inner['sha256']=base.digest(inner)
    if idx==7:mr3.inner_identity(inner)
    elif idx==4:mr1.original_identity(inner)
    else:base.validate_identity(inner)
    return idx,inner

def validate_identity(identity):inner_identity(identity)

def build_model(identity,device='cpu'):
    idx,inner=inner_identity(identity)
    if torch.device(device).type=='cuda':
        if not APPROVED or APPROVED!=identity['authorization']:raise RuntimeError('Explicit current production authorization required')
        mr3.require_environment(idx)
        if idx==7:mr3.APPROVED.set(APPROVED)
    model=adapter(idx).build_model(inner,device)
    model._s45p1_execution=contract(idx)
    return model

def checkpoint(model,optimizer,stream,identity,*args,**kwargs):
    idx,inner=inner_identity(identity)
    if getattr(model,'_s45p1_execution',None)!=contract(idx):raise RuntimeError('Unbound production model')
    value=adapter(idx).checkpoint(model,optimizer,stream,inner,*args,**kwargs)
    return {**value,'format':FORMAT,'identity':copy.deepcopy(identity)}

def restore(value,model,optimizer,stream,identity):
    idx,inner=inner_identity(identity)
    if value.get('format')!=FORMAT or value.get('identity')!=identity or getattr(model,'_s45p1_execution',None)!=contract(idx):
        raise RuntimeError('Reject old or different production checkpoint before mutation')
    form=mr3.FORMAT if idx==7 else 'at1-s45mr1-full-state-v1' if idx==4 else 'at1-supplement45-full-state-v1'
    return adapter(idx).restore({**value,'identity':inner,'format':form},model,optimizer,stream,inner)

def validate_freeze(value,identity,guard):
    inner_identity(identity)
    freeze.validate_freeze(value,identity,guard)
    if value.get('production_manifest_sha256')!=manifest()['sha256'] or value.get('cap_hours')!=240:
        raise RuntimeError('Production240/source freeze mismatch')

def training_function():
    body=mr1.bind_function(training._run,build_model=build_model,checkpoint=checkpoint,restore=restore)
    return mr1.bind_function(training.run_training,_run=body,validate_freeze=validate_freeze)

def audit(model,*args,**kwargs):
    idx=condition_index(*model._supplement_choice[:2])
    if getattr(model,'_s45p1_execution',None)!=contract(idx):raise RuntimeError('Audit requires production binding')
    # The base13 has unchanged forward/private copies; only the already-approved
    # uniform cache resource guard is connected. MR1/MR3 retain their private copies.
    fn=mr3.audit if idx==7 else mr1.audit if idx==4 else mr1.bind_function(numerical.audit,_inference_checks=mr1.inference_checks)
    return fn(model,*args,**kwargs)
