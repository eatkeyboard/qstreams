"""Route the three accepted checkpoint formats through their original builders."""
from dataclasses import replace
import hashlib
import io
import os
import torch
from .common import safe_child

FORMATS = {'original99': 'at1-full-state-v1', 'supplement45': 'at1-s45p1-full-state-v1',
           'r7_18': 'at1-r7-full-state-v1'}
ALLOCATOR_KEYS = ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF', 'PYTORCH_NO_CUDA_MEMORY_CACHING')

def builder(batch):
    if batch == 'original99':
        from qstreams_attn_transfer_run.state import build_model
        from qstreams_attn_transfer_run.identity import validate_identity
    elif batch == 'supplement45':
        from qstreams_attn_transfer_s45p1.runtime import build_model, validate_identity
    elif batch == 'r7_18':
        from qstreams_attn_transfer_r7run.state import build_model
        from qstreams_attn_transfer_r7run.identity import validate_identity
    else:
        raise RuntimeError('Unknown accepted production family')
    return build_model, validate_identity

def allocator(entry):
    return {'PYTORCH_CUDA_ALLOC_CONF': 'backend:native,expandable_segments:True'} if entry['family'] == 'ATTNRES_FULL' else {}

def worker_environment(entry, inherited):
    result = {k: v for k, v in inherited.items() if k not in ALLOCATOR_KEYS}
    result.update(allocator(entry))
    return result

def validate_header(state, entry):
    if (state.get('format') != FORMATS[entry['batch']] or state.get('next_step') != 9155
            or state.get('safe_batch_boundary') is not True):
        raise RuntimeError('Expected the complete accepted production final')
    identity = state['identity']
    if (identity['sha256'] != entry['checkpoint']['identity_sha256']
            or identity['intervention']['family'] != entry['family']
            or identity['intervention']['mode'] != entry['mode']
            or identity['train']['seed'] != entry['seed'] or identity['parameters'] != entry['parameters']):
        raise RuntimeError('Checkpoint identity/structure/seed mismatch')
    build, validate = builder(entry['batch'])
    validate(identity)
    if identity['phase'] == 'cpu_fixture':
        raise RuntimeError('Fixture identities are never accepted as test models')
    return identity, build

def from_state(state, entry, *, device='cpu', guard=None):
    identity, build = validate_header(state, entry)
    if torch.device(device).type == 'cuda':
        if guard is None:
            raise PermissionError('T1 GPU loading requires a new resource guard')
        guard.check('load')
        actual = {k: os.environ[k] for k in ALLOCATOR_KEYS if k in os.environ}
        if actual != allocator(entry):
            raise RuntimeError('Wrong per-model allocator; use a fresh worker')
    # CPU construction keeps historical training authorizations separate from T1.
    with torch.random.fork_rng(devices=[]):
        model = build(identity, 'cpu')
    from qstreams_attn_transfer_run.state import finite_tree
    finite_tree(state['model'])
    model.load_state_dict(state['model'], strict=True)
    model.runtime = replace(model.runtime, micro_batch=1, compiled=False, prefetch=0)
    model.eval().requires_grad_(False)
    return model.to(device)

def load_model(root, entry, guard):
    guard.check('checkpoint')
    checkpoint = entry['checkpoint']
    path = safe_child(root, checkpoint['path'])
    if path.stat().st_size != checkpoint['bytes']:
        raise RuntimeError('Accepted final size changed')
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != checkpoint['sha256']:
        raise RuntimeError('Accepted final SHA changed')
    state = torch.load(io.BytesIO(body), map_location='cpu', weights_only=False)
    del body
    return from_state(state, entry, device='cuda', guard=guard)
