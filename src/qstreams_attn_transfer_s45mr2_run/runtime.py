"""GPU adapter around the immutable, CPU-verified MR2 execution proposal."""
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
import copy
import torch
from qstreams_attn_transfer_s45mr2 import runtime as proposal
from qstreams_attn_transfer_s45mr1 import runtime as prior
from qstreams_attn_transfer_supplement_run import identity as base_id, catalog, numerical

APPROVED = ContextVar('validated_mr2_authorization', default=None)
PROPOSAL_SHA = '3f335d1a76a09da4dfb90f536a965dd048c4a52083f106d9c2de2d867eb58d43'
MR1_SHA = 'f431d0efa75bc3384a10aa9a102284e8c3d15552e5132012443264f63d422c05'
FORMAT = 'at1-s45mr2-approved-full-state-v1'

def manifest():
    files = {p.name: base_id.file_sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}
    return {'files': files, 'sha256': base_id.digest(files)}

def policy():
    if proposal.manifest()['sha256'] != PROPOSAL_SHA or prior.manifest()['sha256'] != MR1_SHA:
        raise RuntimeError('Frozen MR2 proposal or MR1 source changed')
    return {'version': 's45mr2-authorized-gpu-v1', 'source': manifest()['sha256'],
            'proposal': PROPOSAL_SHA, 'MR1': MR1_SHA, 'candidate_indices': [7],
            'allocated_bytes': 28*2**30, 'reserved_bytes': 30*2**30,
            'automatic_retry': False, 'formal45_authorized': False}

def make_identity(*args, **kwargs):
    value = proposal.make_identity(*args, **kwargs)
    value['execution_adapter'] = policy()
    value['sha256'] = base_id.digest({k:v for k,v in value.items() if k != 'sha256'})
    return value

def inner_identity(value):
    if (value.get('sha256') != base_id.digest({k:v for k,v in value.items() if k != 'sha256'}) or
            value.get('execution_adapter') != policy()):
        raise RuntimeError('Approved MR2 adapter identity changed')
    inner = {k:v for k,v in value.items() if k not in ('sha256', 'execution_adapter')}
    inner['sha256'] = base_id.digest(inner)
    proposal.inner_identity(inner)
    return inner

def build_model(identity, device='cpu'):
    inner = inner_identity(identity)
    if torch.device(device).type != 'cpu' and (not APPROVED.get() or APPROVED.get() != identity['authorization']):
        raise RuntimeError('GPU construction requires the currently validated MR2 approval')
    # The proposal's CPU-only entry stays immutable; this separate approved adapter
    # binds its exact policies after the original shape/recipe/state validation.
    model = proposal.apply_policy(prior.build_model(proposal.inner_identity(inner), device))
    model._s45mr2_adapter = policy()
    return model

def checkpoint(model, optimizer, stream, identity, *args, **kwargs):
    inner = inner_identity(identity)
    if getattr(model, '_s45mr2_adapter', None) != policy():
        raise RuntimeError('Unbound approved MR2 model')
    state = proposal.checkpoint(model, optimizer, stream, inner, *args, **kwargs)
    return {**state, 'format': FORMAT, 'identity': copy.deepcopy(identity)}

def restore(state, model, optimizer, stream, identity):
    inner = inner_identity(identity)
    if (state.get('format') != FORMAT or state.get('identity') != identity or
            getattr(model, '_s45mr2_adapter', None) != policy()):
        raise RuntimeError('Approved MR2 restore refuses old/different execution')
    return proposal.restore({**state, 'format': 'at1-s45mr2-full-state-v1', 'identity': inner},
                            model, optimizer, stream, inner)

def private_copy(model, *, precision=None, micro=1):
    if (getattr(model, '_s45mr2_adapter', None) != policy() or
            getattr(model, '_s45mr2_execution', None) != proposal.policy()):
        raise RuntimeError('Numerical copies require the complete MR2 policy')
    family, mode, rank = model._supplement_choice
    runtime = replace(model.runtime, precision=precision or model.runtime.precision, micro_batch=micro)
    other = proposal.apply_policy(prior.construct(model.config, family, mode, model.seed, runtime, rank))
    other._s45mr2_adapter = policy()
    other.to(model.embedding.weight.device)
    other.load_state_dict(model.state_dict(), strict=True)
    return other

audit = prior.bind_function(numerical.audit, _copy_model=private_copy,
                            _inference_checks=prior.inference_checks)
memory_check = prior.memory_check
