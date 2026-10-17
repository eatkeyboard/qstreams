"""Read the accepted S45 production format and validate its production identity.

The original SD1 modules and saved failure remain immutable. This proposed loader
does not authorize execution; a new continuation decision and source binding are
required before it can replace the failed loading entry in a new cloud process.
"""
from dataclasses import replace
import hashlib
import io
import torch

from qstreams_attn_transfer_s45p1.runtime import FORMAT, build_model, validate_identity
from qstreams_attn_transfer_supplement_run.state import finite_tree
from qstreams_signed_ffn_v1.directions import inventory
from qstreams_signed_ffn_v1.execution import ART
from qstreams_signed_ffn_v1.guards import checkpoint_path
from qstreams_signed_ffn_v1.plan import CONDITIONS


def from_state(state, entry, *, device='cpu'):
    if ((entry['family'], entry['mode']) not in CONDITIONS or state.get('format') != FORMAT
            or state.get('next_step') != 9155 or state.get('safe_batch_boundary') is not True):
        raise RuntimeError('Expected an accepted complete S45 production final')
    identity=state['identity']
    if (identity['sha256'] != entry['checkpoint']['identity_sha256']
            or identity['intervention']['family'] != entry['family']
            or identity['intervention']['mode'] != entry['mode']
            or identity['train']['seed'] != entry['seed']):
        raise RuntimeError('Checkpoint family/mode/seed/identity mismatch')
    validate_identity(identity)
    if identity['production_execution']['qualified_adapter'] != 'base93':
        raise RuntimeError('These four SD1 structures require the original base93 implementation')
    model=build_model(identity, 'cpu')
    finite_tree(state['model'])
    model.load_state_dict(state['model'], strict=True)
    model.runtime=replace(model.runtime, micro_batch=1, compiled=False, prefetch=0)
    model.eval().requires_grad_(False)
    inventory(model)
    return model.to(device)


def load_model(entry):
    ck=entry['checkpoint'];path=checkpoint_path(ART,ck['path'])
    if path.stat().st_size != ck['bytes']:
        raise RuntimeError('Accepted checkpoint size changed')
    body=path.read_bytes()
    if hashlib.sha256(body).hexdigest() != ck['sha256']:
        raise RuntimeError('Accepted checkpoint SHA changed')
    state=torch.load(io.BytesIO(body),map_location='cpu',weights_only=False)
    del body
    return from_state(state,entry,device='cuda')
