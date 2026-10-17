"""Exactly six R7 conditions; all accepted144 models remain separate."""
from functools import lru_cache
import torch
from qstreams_attn_transfer_r7.config import NEW_CONDITIONS, additional_order
from qstreams_attn_transfer_r7.model import build_model

CONDITIONS = NEW_CONDITIONS


def run_order():
    return additional_order()


def core_variant(family):
    if family not in ('HC', 'MHC', 'GR'): raise ValueError('Not an R7 host')
    return family


def construct(config, family, mode, seed, runtime, rank=16):
    if (family, mode) not in CONDITIONS: raise ValueError('Not an R7 condition')
    model = build_model(config, family, mode, seed, runtime, rank=rank)
    model._supplement_choice = (family, mode, rank)
    return model


@lru_cache(maxsize=128)
def description(config, family, mode, rank=16):
    from qstreams_v2_32.config import RuntimeConfig
    with torch.device('meta'):
        model = construct(config, family, mode, 1001, RuntimeConfig(micro_batch=32), rank)
    return {'implementation': 'qstreams_attn_transfer_r7', 'family': family, 'mode': mode,
        'rank': rank, 'method': model.transfer_identity(),
        'parameter_shapes': {n: list(p.shape) for n,p in model.named_parameters()},
        'parameters': sum(p.numel() for p in model.parameters()),
        'core_optimizer_variant': core_variant(family), 'old_unpruned_main_checkpoint_accepted': False,
        'execution_policy': 'eager native allocator; unchanged equations; cache resource guards28/30GiB'}
