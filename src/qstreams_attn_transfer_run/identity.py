"""Bind all three interventions, data, runtime and source to every checkpoint."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any

from qstreams_attn_transfer.config import (FAMILIES, MODES, SEEDS, STEPS, TARGETS,
    LORA_OUTPUT_MODES, LORA_FFN_MODES, FIXED_READ_MODES, MULTI_OUTPUT_MODES,
    parameter_count, run_order, validate_choice)
from qstreams_attn_transfer.factorial import CELLS, FACTORS
from qstreams_v2_32.config import ModelConfig, RuntimeConfig, TrainConfig
from . import VERSION

REPO = Path(__file__).resolve().parents[2]
PROTOCOL_SHA = 'c1268749bd4b238e1e5893d59d984d996e148fb5d92edac59c38a87b812ab588'


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_manifest() -> dict[str, Any]:
    # Includes imported immutable host helpers as well as AT1 and this entry.
    paths = []
    for name in ('qstreams_v2_32', 'qstreams_attn_transfer', 'qstreams_attn_transfer_run'):
        paths.extend((REPO / 'src' / name).glob('*.py'))
    paths += [REPO / 'protocol/qstreams-attn-transfer-r1.json',
              REPO / 'protocol/qstreams-v2-32.json',
              REPO / 'requirements/qstreams-v2-32-cloud-lock.txt',
              REPO / 'requirements/qstreams-v2-32-cpu-lock.txt']
    if any(p.is_symlink() or REPO not in p.resolve().parents for p in paths):
        raise RuntimeError('Source allowlist escaped repository')
    files = {p.relative_to(REPO).as_posix(): file_sha(p) for p in sorted(paths)}
    if files['protocol/qstreams-attn-transfer-r1.json'] != PROTOCOL_SHA:
        raise RuntimeError('AT1 science protocol changed')
    return {'files': files, 'sha256': digest(files)}


def intervention(family: str, mode: str, rank: int = 16) -> dict[str, Any]:
    validate_choice(family, mode)
    if type(rank) is not int or rank < 1:
        raise ValueError('Invalid rank')
    a, f = mode in LORA_OUTPUT_MODES, mode in LORA_FFN_MODES
    cell = next((dict(zip(FACTORS, bits)) for bits, name in CELLS.items() if name == mode), None)
    def lora(enabled: bool, target: str, namespace: str) -> dict[str, Any]:
        return {'branches': 3 if enabled else 0, 'target': target if enabled else None,
                'rank': rank if enabled else None, 'alpha': rank if enabled else None,
                'scale': 1 if enabled else None, 'includes_last_layer': enabled,
                'A_init': 'private_CPU_FP32_uniform_plusminus_1_over_sqrt_input' if enabled else None,
                'B_init': 'zero' if enabled else None, 'namespace': namespace if enabled else None,
                'base_trainable': True, 'factor_weight_decay': .1 if enabled else None,
                'bias': False, 'dropout': 0, 'runtime_merge': False}
    return {'family': family, 'mode': mode, 'factorial_cell': cell,
            'read': 'mean_of_normalized_slots' if mode == 'merged' else
                    'separate_qkv_slots' if mode in FIXED_READ_MODES else 'native_host',
            'slots': [1, 2, 3] if mode in FIXED_READ_MODES else None,
            'attention_pre_removed': mode in FIXED_READ_MODES,
            'full_output_matrices': 4 if mode in MULTI_OUTPUT_MODES else 1,
            'full_output_init': 'copy_main_then_independent' if mode in MULTI_OUTPUT_MODES else None,
            'attention_lora': lora(a, 'attention_output', 'seed/layer/output_lora/stream/A'),
            'ffn_lora': lora(f, 'down_only', 'seed/layer/ffn_lora/stream/down/A'),
            'ffn_input': 'one_host_read_and_norm_shared', 'ffn_up_gelu_down_calls': [1, 1, 1],
            'host_C_post': 'unchanged', 'final_read': 'sum_four_then_norm',
            'initialization_namespace': 'qstreams-v2.0', 'all_weights_from_scratch': True}


def make_identity(family: str, mode: str, model: ModelConfig, train: TrainConfig,
                  runtime: RuntimeConfig, *, source: str, data: dict, environment: dict,
                  phase: str, rank: int = 16, authorization: str | None = None,
                  freeze: str | None = None) -> dict[str, Any]:
    validate_choice(family, mode)
    model.validate(); train.validate(); runtime.validate(train.batch)
    if train.variant != family or runtime.compiled or runtime.prefetch != 0:
        raise ValueError('Host/entry mismatch or forbidden execution')
    if phase not in ('cpu_fixture', 'qualification', 'train'):
        raise ValueError('Invalid phase')
    if phase != 'cpu_fixture':
        if (model != ModelConfig(layers=16) or train.seed not in SEEDS or
            train.lr != .001 or train.batch != 32 or train.context != 1024 or
            train.steps != STEPS or train.actual_tokens != TARGETS or
            train.weight_decay != .1 or train.clip != 1 or rank != 16 or
            runtime.micro_batch not in (16, 32)):
            raise ValueError('Frozen AT1 dimensions/recipe changed')
        runtime.validate(32, scientific=True)
        if not authorization or (phase == 'train' and not freeze):
            raise RuntimeError('AT1 authorization and production freeze required')
    if not source or not data or not environment:
        raise ValueError('Source/data/environment binding required')
    payload = {'entry_version': VERSION, 'protocol_file_sha256': PROTOCOL_SHA,
               'intervention': intervention(family, mode, rank),
               'model': asdict(model), 'train': asdict(train), 'runtime': asdict(runtime),
               'parameters': parameter_count(model, family, mode, lora_rank=rank),
               'source': source, 'data': data, 'environment': environment,
               'phase': phase, 'authorization': authorization, 'freeze': freeze}
    return {**payload, 'sha256': digest(payload)}


def validate_identity(identity: dict) -> None:
    body = {k: v for k, v in identity.items() if k != 'sha256'}
    if identity.get('sha256') != digest(body):
        raise RuntimeError('Run identity checksum mismatch')
    rebuilt = make_identity(identity['intervention']['family'], identity['intervention']['mode'],
        ModelConfig(**identity['model']), TrainConfig(**identity['train']),
        RuntimeConfig(**identity['runtime']), source=identity['source'], data=identity['data'],
        environment=identity['environment'], phase=identity['phase'],
        rank=identity['intervention']['attention_lora']['rank'] or
             identity['intervention']['ffn_lora']['rank'] or 16,
        authorization=identity['authorization'], freeze=identity['freeze'])
    if rebuilt != identity:
        raise RuntimeError('Incomplete or inconsistent AT1 identity')
