"""The effective R2/DC1/R3/R5/TC1/R6 implementations, with exact order."""
from __future__ import annotations

import importlib
from functools import lru_cache
import torch
from qstreams_attn_transfer_r6.config import combined_order
from qstreams_attn_transfer.config import run_order as original_order


def run_order():
    rows = combined_order()
    if rows[:99] != original_order() or len(rows) != 144:
        raise RuntimeError('The accepted99 prefix or combined144 order changed')
    return rows[99:]


CONDITIONS = tuple(dict.fromkeys((r['family'], r['mode']) for r in run_order()))
assert len(CONDITIONS) == 15


def implementation(family, mode):
    if (family, mode) not in CONDITIONS:
        raise ValueError('Not a pending S45 condition')
    if mode.endswith('_main'):
        return 'qstreams_attn_transfer_tc1'
    if family == 'JOINT_FFN': return 'qstreams_attn_transfer_r3'
    if family in ('INDEPENDENT_FFN', 'SINGLE_MATCHED'): return 'qstreams_attn_transfer_r5'
    if family == 'SINGLE_STANDARD': return 'qstreams_attn_transfer_r6'
    return 'qstreams_attn_transfer_r2'


def core_variant(family):
    # TrainConfig supplies the shared optimizer/schedule only. The actual
    # architecture is always selected by the complete family/mode identity.
    return family if family in ('HC', 'MHC', 'GR', 'MUDD') else 'B'


def construct(config, family, mode, seed, runtime, rank=16):
    package = implementation(family, mode)
    module = importlib.import_module(package+'.model')
    with torch.random.fork_rng(devices=[]):
        if package == 'qstreams_attn_transfer_r3':
            model = module.JointFFNDecoder(config, seed, runtime)
        elif package == 'qstreams_attn_transfer_r2':
            model = module.build_model(config, family, mode, seed, runtime, lora_rank=rank)
        else:
            model = module.build_model(config, family, mode, seed, runtime)
    # Python-only execution label: no parameter, buffer or forward mutation.
    model._supplement_choice = (family, mode, rank)
    return model


@lru_cache(maxsize=128)
def description(config, family, mode, rank=16):
    from qstreams_v2_32.config import RuntimeConfig
    with torch.device('meta'):
        model = construct(config, family, mode, 1001, RuntimeConfig(micro_batch=32), rank)
    method = model.method_identity() if hasattr(model, 'method_identity') else model.transfer_identity()
    shapes = {n: list(p.shape) for n, p in model.named_parameters()}
    return {'implementation': implementation(family, mode), 'family': family, 'mode': mode,
            'rank': rank, 'method': method, 'parameter_shapes': shapes,
            'parameters': sum(p.numel() for p in model.parameters()),
            'core_optimizer_variant': core_variant(family),
            'old_unpruned_main_checkpoint_accepted': False}
