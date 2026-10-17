"""Full AttnRes: recompute depth reads, attention internals, and FFN internals."""
from pathlib import Path
from types import MethodType
import copy
import torch
from torch.utils.checkpoint import checkpoint as recompute
from qstreams_attn_transfer_s45mr1 import runtime as prior
from qstreams_attn_transfer_supplement_run import identity as base_id

def manifest():
    files={p.name:base_id.file_sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}
    return {'files':files,'sha256':base_id.digest(files)}

def policy():
    return {'version':'s45mr2-full-attnres-sublayer-nonreentrant-v1','source':manifest()['sha256'],
        'MR1_source':prior.manifest()['sha256'],'family':'ATTNRES_FULL','mode':'baseline',
        'segments':['depth_read','attention_including_input_norm_qkv_rope_sdpa','ffn_up_gelu_down'],
        'use_reentrant':False,'preserve_rng_state':True,'micro_batch_changed':False,
        'model_equations_parameters_initialization_changed':False,'no_grad_execution':'original modules'}

def _attention(self, layer, reads, positions, past, offset, role):
    call=self._mr2_original_attention
    if not torch.is_grad_enabled(): return call(layer,reads,positions,past,offset,role)
    # Per-call closed-over layer/past/offset do not mutate during this backward.
    return recompute(lambda x,p:call(layer,x,p,past,offset,role),reads,positions,
                     use_reentrant=False,preserve_rng_state=True)

def _ffn(self, x):
    call=self._mr2_original_forward
    if not torch.is_grad_enabled(): return call(x)
    return recompute(call,x,use_reentrant=False,preserve_rng_state=True)

def apply_policy(model):
    if model._supplement_choice[:2]!=('ATTNRES_FULL','baseline'):
        raise ValueError('MR2 is only proposed for the remaining Full AttnRes failure')
    model._mr2_original_attention=model._attention
    model._attention=MethodType(_attention,model)
    for layer in model.layers:
        ffn=layer.ffns['0'];ffn._mr2_original_forward=ffn.forward
        ffn.forward=MethodType(_ffn,ffn)
    model._s45mr2_execution=policy()
    return model

def make_identity(*args,**kwargs):
    value=prior.make_identity(*args,**kwargs)
    if value['intervention']['family']!='ATTNRES_FULL':raise ValueError('Only Full AttnRes is in MR2')
    value['execution_mr2']=policy()
    value['sha256']=base_id.digest({k:v for k,v in value.items() if k!='sha256'})
    return value

def inner_identity(value):
    if (value.get('sha256')!=base_id.digest({k:v for k,v in value.items() if k!='sha256'}) or
        value.get('execution_mr2')!=policy() or value['intervention']['family']!='ATTNRES_FULL'):
        raise RuntimeError('MR2 execution identity changed')
    inner={k:v for k,v in value.items() if k not in ('execution_mr2','sha256')}
    inner['sha256']=base_id.digest(inner);prior.original_identity(inner)
    return inner

def build_model(identity,device='cpu'):
    if torch.device(device).type!='cpu':
        raise RuntimeError('MR2 CPU proposal has no GPU authorization or dispatch entry')
    return apply_policy(prior.build_model(inner_identity(identity),device))

def checkpoint(model,optimizer,stream,identity,*args,**kwargs):
    if getattr(model,'_s45mr2_execution',None)!=policy():raise RuntimeError('Unbound MR2 model')
    state=prior.checkpoint(model,optimizer,stream,inner_identity(identity),*args,**kwargs)
    return {**state,'identity':copy.deepcopy(identity),'format':'at1-s45mr2-full-state-v1'}

def restore(state,model,optimizer,stream,identity):
    inner=inner_identity(identity)
    if (state.get('format')!='at1-s45mr2-full-state-v1' or state.get('identity')!=identity or
        getattr(model,'_s45mr2_execution',None)!=policy()):raise RuntimeError('MR2 restore refuses old or different execution')
    return prior.restore({**state,'identity':inner,'format':'at1-s45mr1-full-state-v1'},model,optimizer,stream,inner)
