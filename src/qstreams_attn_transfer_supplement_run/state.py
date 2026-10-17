"""Validate the whole transaction before restoring model, AdamW, RNG or cursor."""
from __future__ import annotations

import math
import random
from typing import Any
import numpy as np
import torch
from qstreams_attn_transfer.model import TransferDecoder
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from qstreams_v2_32.training import optimizer_for, rng_state, restore_rng
from .identity import validate_identity


def build_model(identity: dict, device: str = 'cpu'):
    from .catalog import construct
    validate_identity(identity)
    if torch.device(device).type == 'cuda' and identity['phase'] == 'cpu_fixture':
        raise RuntimeError('A CPU fixture cannot launch CUDA')
    it = identity['intervention']
    model = construct(ModelConfig(**identity['model']), it['family'], it['mode'],
        identity['train']['seed'], RuntimeConfig(**identity['runtime']), it['rank']).to(device)
    if sum(p.numel() for p in model.parameters()) != identity['parameters']:
        raise RuntimeError('S45 actual parameter count changed')
    return model


def optimizer_names(model: TransferDecoder, optimizer: torch.optim.Optimizer) -> list[list[str]]:
    names = {id(p): n for n, p in model.named_parameters()}
    return [[names[id(p)] for p in group['params']] for group in optimizer.param_groups]


def finite_tree(value: Any) -> None:
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
            raise FloatingPointError('Nonfinite state tensor')
    elif isinstance(value, dict):
        for item in value.values(): finite_tree(item)
    elif isinstance(value, (list, tuple)):
        for item in value: finite_tree(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError('Nonfinite state scalar')


def checkpoint(model: TransferDecoder, optimizer: torch.optim.Optimizer, stream: Any,
               identity: dict, step: int, elapsed: float, *, pending_log: list | None = None,
               opening: dict | None = None, diagnostics_done: list[int] | None = None) -> dict:
    train = TrainConfig(**identity['train'])
    if stream.consumed != step or not 0 <= step <= train.steps:
        raise RuntimeError('Cannot publish an uncommitted data cursor')
    return {'format': 'at1-supplement45-full-state-v1', 'identity': identity, 'safe_batch_boundary': True,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'optimizer_names': optimizer_names(model, optimizer), 'rng': rng_state(),
            'data': stream.state_dict(), 'next_step': step, 'elapsed_seconds': elapsed,
            'scheduler': {'completed_steps': step, 'next_lr': train.learning_rate(step)},
            'pending_log': pending_log or [], 'opening': opening or {},
            'diagnostics_done': diagnostics_done or []}


def restore(state: dict, model: TransferDecoder, optimizer: torch.optim.Optimizer,
            stream: Any, identity: dict) -> tuple[int, float]:
    validate_identity(identity)
    if (state.get('format') != 'at1-supplement45-full-state-v1' or state.get('identity') != identity or
            state.get('safe_batch_boundary') is not True):
        raise RuntimeError('Changed identity or unsafe checkpoint')
    train = TrainConfig(**identity['train'])
    step = state['next_step']
    if type(step) is not int or not 0 <= step <= train.steps:
        raise RuntimeError('Invalid completed step')
    if state['scheduler'] != {'completed_steps': step, 'next_lr': train.learning_rate(step)}:
        raise RuntimeError('Scheduler does not match committed step')
    expected_data = {**stream.state_dict(), 'consumed_batches': step}
    if state['data'] != expected_data:
        raise RuntimeError('Data prefix/order/cursor mismatch')
    if state['optimizer_names'] != optimizer_names(model, optimizer):
        raise RuntimeError('Optimizer parameter-name order differs')
    current = model.state_dict()
    if current.keys() != state['model'].keys() or any(
        current[n].shape != p.shape or current[n].dtype != p.dtype for n, p in state['model'].items()):
        raise RuntimeError('Model tensor keys/shapes/dtypes differ')
    opt = state['optimizer']; expected_opt = optimizer.state_dict()
    if len(opt['param_groups']) != len(expected_opt['param_groups']):
        raise RuntimeError('AdamW group inventory differs')
    parameters = dict(model.named_parameters()); ids = []
    for group, expected, names in zip(opt['param_groups'], expected_opt['param_groups'], state['optimizer_names']):
        if set(group) != set(expected):
            raise RuntimeError('AdamW options differ')
        for key in group:
            if key != 'lr' and group[key] != expected[key]:
                raise RuntimeError(f'AdamW group changed: {key}')
        if group['lr'] != (train.learning_rate(step-1) if step else train.lr):
            raise RuntimeError('Stored applied learning rate differs')
        for index, name in zip(group['params'], names):
            ids.append(index)
            if step:
                entry = opt['state'].get(index, {})
                if set(entry) != {'step', 'exp_avg', 'exp_avg_sq'} or float(entry['step']) != step:
                    raise RuntimeError(f'Missing/inconsistent AdamW moments: {name}')
                for key in ('exp_avg', 'exp_avg_sq'):
                    if entry[key].shape != parameters[name].shape or entry[key].dtype != parameters[name].dtype:
                        raise RuntimeError('AdamW moment shape/dtype differs')
    if set(opt['state']) != (set(ids) if step else set()):
        raise RuntimeError('Optimizer moment inventory differs')
    if state['elapsed_seconds'] < 0 or len(state['pending_log']) > step:
        raise RuntimeError('Invalid recovery metadata')
    finite_tree(state)
    # Private validation must not advance global RNG before all checks pass.
    rng = state['rng']
    if set(rng) != {'python', 'numpy', 'torch', 'cuda'}:
        raise RuntimeError('Incomplete RNG state')
    random.Random().setstate(rng['python'])
    np.random.RandomState().set_state(rng['numpy'])
    torch.Generator(device='cpu').set_state(rng['torch'].cpu())
    cuda = model.embedding.weight.is_cuda
    if cuda and (rng['cuda'] is None or len(rng['cuda']) != torch.cuda.device_count()):
        raise RuntimeError('Missing CUDA RNG states')
    if not cuda and rng['cuda'] is not None:
        raise RuntimeError('CUDA state cannot be restored by CPU fixture')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(opt)
    stream.restore(state['data'])
    restore_rng(rng)
    return step, state['elapsed_seconds']
