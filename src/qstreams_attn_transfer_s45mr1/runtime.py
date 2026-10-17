"""Isolated execution adapter. The frozen model equations and modules stay intact."""
from dataclasses import replace
from pathlib import Path
from types import FunctionType, MethodType
import copy
import torch
from torch.utils.checkpoint import checkpoint as recompute
from qstreams_attn_transfer_r2.model import DepthRead
from qstreams_attn_transfer_supplement_run import catalog, identity as base_id, state as base_state
from qstreams_attn_transfer_supplement_run import numerical as base_numeric
from qstreams_v2_32.config import ModelConfig, RuntimeConfig

VERSION = 's45mr1-depthread-nonreentrant-v1'


def manifest():
    root = Path(__file__).resolve().parent
    files = {p.name: base_id.file_sha(p) for p in sorted(root.glob('*.py'))}
    return {'files': files, 'sha256': base_id.digest(files)}


def policy(family):
    return {'version': VERSION, 'extension_source_sha256': manifest()['sha256'],
            'cache_allocated_bytes': 28*2**30, 'cache_reserved_bytes': 30*2**30,
            'depth_read_checkpoint': family == 'ATTNRES_FULL',
            'use_reentrant': False, 'preserve_rng_state': True,
            'history_snapshot': 'immutable tuple at forward time',
            'no_grad_execution': 'original DepthRead.forward'}


def _depth_forward(self, history):
    # The caller appends to its list after every sublayer. Capturing that list
    # would silently change the function on backward, so save its tuple now.
    values = tuple(history)
    if not torch.is_grad_enabled():
        return DepthRead.forward(self, values)
    return recompute(lambda *xs: DepthRead.forward(self, xs), *values,
                     use_reentrant=False, preserve_rng_state=True)


def apply_policy(model):
    family = model._supplement_choice[0]
    if family == 'ATTNRES_FULL':
        for read in model.depth_reads:
            read.forward = MethodType(_depth_forward, read)
    model._s45mr1_execution = policy(family)
    return model


def construct(*args, **kwargs):
    return apply_policy(catalog.construct(*args, **kwargs))


def make_identity(*args, **kwargs):
    value = base_id.make_identity(*args, **kwargs)
    value['execution_mr1'] = policy(value['intervention']['family'])
    value['sha256'] = base_id.digest({k: v for k, v in value.items() if k != 'sha256'})
    return value


def original_identity(value):
    if value.get('sha256') != base_id.digest({k: v for k, v in value.items() if k != 'sha256'}):
        raise RuntimeError('MR1 identity checksum differs')
    if value.get('execution_mr1') != policy(value['intervention']['family']):
        raise RuntimeError('Missing or changed explicit MR1 execution identity')
    base = {k: v for k, v in value.items() if k not in ('execution_mr1', 'sha256')}
    base['sha256'] = base_id.digest(base)
    base_id.validate_identity(base)
    return base


def build_model(identity, device='cpu'):
    base = original_identity(identity)
    return apply_policy(base_state.build_model(base, device))


def checkpoint(model, optimizer, stream, identity, *args, **kwargs):
    base = original_identity(identity)
    if getattr(model, '_s45mr1_execution', None) != identity['execution_mr1']:
        raise RuntimeError('Checkpoint model did not receive the bound execution policy')
    value = base_state.checkpoint(model, optimizer, stream, base, *args, **kwargs)
    return {**value, 'format': 'at1-s45mr1-full-state-v1', 'identity': copy.deepcopy(identity)}


def restore(value, model, optimizer, stream, identity):
    base = original_identity(identity)
    if (value.get('format') != 'at1-s45mr1-full-state-v1' or value.get('identity') != identity or
            getattr(model, '_s45mr1_execution', None) != identity['execution_mr1']):
        raise RuntimeError('MR1 recovery rejects old or changed execution identity')
    # The complete original transactional validator runs before any mutation.
    return base_state.restore({**value, 'format': 'at1-supplement45-full-state-v1',
                               'identity': base}, model, optimizer, stream, base)


def memory_check():
    if torch.cuda.is_initialized() and (torch.cuda.max_memory_allocated() >= 28*2**30 or
                                       torch.cuda.max_memory_reserved() >= 30*2**30):
        raise torch.cuda.OutOfMemoryError('Approved S45 MR1 whole-worker28/30GiB memory cap')


@torch.no_grad()
def cached_logits(model, ids, parts, *, check=lambda: None, head_chunk=2048):
    # Same operations/order as the frozen helper, only its two guards change.
    if sum(parts) != ids.shape[1] or min(parts) < 1:
        raise ValueError('Invalid cache partition')
    cache = None; offset = 0; hidden = []
    for count in parts:
        check()
        out = model(ids[:, offset:offset+count], cache=cache, use_cache=True)
        hidden.append(out.hidden); cache = out.cache; offset += count
        if ids.is_cuda: memory_check()
    features = torch.cat(hidden, dim=1); flat = features.flatten(0, 1); logits = []
    for start in range(0, len(flat), head_chunk):
        check(); logits.append(model.logits(flat[start:start+head_chunk]).cpu())
        if ids.is_cuda: memory_check()
    return torch.cat(logits, dim=0).reshape(*ids.shape, -1), cache


def private_copy(model, *, precision=None, micro=1):
    if getattr(model, '_s45mr1_execution', None) != policy(model._supplement_choice[0]):
        raise RuntimeError('Private numerical copies require bound MR1 policy')
    family, mode, rank = model._supplement_choice
    runtime = replace(model.runtime, precision=precision or model.runtime.precision, micro_batch=micro)
    other = construct(model.config, family, mode, model.seed, runtime, rank).to(model.embedding.weight.device)
    other.load_state_dict(model.state_dict(), strict=True)
    return other


def bind_function(function, **overrides):
    """Keep the exact frozen bytecode, substituting only explicit dependencies."""
    result = FunctionType(function.__code__, {**function.__globals__, **overrides},
                          function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


inference_checks = torch.no_grad()(bind_function(base_numeric._inference_checks.__wrapped__,
                                               cached_logits=cached_logits))
audit = bind_function(base_numeric.audit, _copy_model=private_copy, _inference_checks=inference_checks)
