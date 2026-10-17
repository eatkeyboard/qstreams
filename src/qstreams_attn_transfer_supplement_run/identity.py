"""Bind effective shapes/readout/LoRA/anchor history without editing old source."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import copy
from qstreams_v2_32.config import ModelConfig, TrainConfig, RuntimeConfig
from qstreams_attn_transfer.config import SEEDS, STEPS, TARGETS
from qstreams_attn_transfer_run.identity import digest, file_sha, REPO, source_manifest as original_source
from . import VERSION
from .catalog import description, core_variant

ORIGINAL_SOURCE = '63afdc7839fc364a8ddff92697e80a828701868e19d9b5c4c50d329dba87c871'
ACCEPTANCE_SHA = '627c4ff7189eeaaf5fa5a1b38a81773130b9efc210d171ade10a654cc842bc7d'
ANCHOR = '2026-10-01T05:24:11.139456Z'
CLOCK_SHA = 'ad13bb12b8445490e91957aaa9036675192060ac0dd3df34eb8e24748bb3e60b'


def protocol_lineage():
    return {f'protocol/qstreams-attn-transfer-{v}.json': file_sha(REPO/f'protocol/qstreams-attn-transfer-{v}.json')
            for v in ('r1', 'r2', 'r3', 'r4', 'r5', 'tc1', 'r6')}


def source_manifest():
    prior = original_source()
    if prior['sha256'] != ORIGINAL_SOURCE:
        raise RuntimeError('Accepted99 scientific/source55 bytes changed')
    files = dict(prior['files'])
    for package in ('r2', 'r3', 'r4', 'r5', 'r6', 'tc1', 'supplement_run'):
        for path in (REPO/'src'/f'qstreams_attn_transfer_{package}').glob('*.py'):
            if path.is_symlink() or REPO not in path.resolve().parents:
                raise RuntimeError('Source escaped allowlist')
            files[path.relative_to(REPO).as_posix()] = file_sha(path)
    files.update(protocol_lineage())
    return {'files': dict(sorted(files.items())), 'sha256': digest(files),
            'original55_sha256': prior['sha256']}


def make_identity(family, mode, model, train, runtime, *, source, data, environment,
                  phase, rank=16, authorization=None, freeze=None):
    model.validate(); train.validate(); runtime.validate(train.batch)
    if (train.variant != core_variant(family) or runtime.compiled or runtime.prefetch != 0 or
            train.context != model.context or phase not in ('cpu_fixture', 'qualification', 'train')):
        raise ValueError('S45 recipe/phase/core variant mismatch')
    if phase != 'cpu_fixture':
        if (model != ModelConfig(layers=16) or train.seed not in SEEDS or
                train.lr != .001 or train.batch != 32 or train.context != 1024 or
                train.steps != STEPS or train.actual_tokens != TARGETS or
                train.weight_decay != .1 or train.clip != 1 or rank != 16 or runtime.micro_batch != 32):
            raise ValueError('Frozen S45 recipe changed')
        runtime.validate(32, scientific=True)
        if not authorization or (phase == 'train' and not freeze):
            raise RuntimeError('Supplement resource approval and train freeze required')
    if not source or not data or not environment:
        raise ValueError('Complete bindings required')
    spec = copy.deepcopy(description(model, family, mode, rank))
    body = {'entry_version': VERSION, 'protocol_lineage': protocol_lineage(),
        'original99_acceptance_sha256': ACCEPTANCE_SHA,
        'intervention': spec, 'parameters': spec['parameters'],
        'model': asdict(model), 'train': asdict(train), 'runtime': asdict(runtime),
        'source': source, 'data': data, 'environment': environment, 'phase': phase,
        'authorization': authorization, 'freeze': freeze, 'SA1_inherited': False,
        'allocated_bytes': 28*2**30, 'reserved_bytes': 30*2**30}
    return {**body, 'sha256': digest(body)}


def validate_identity(identity):
    if identity.get('sha256') != digest({k:v for k,v in identity.items() if k != 'sha256'}):
        raise RuntimeError('S45 identity checksum mismatch')
    it = identity['intervention']
    rebuilt = make_identity(it['family'], it['mode'], ModelConfig(**identity['model']),
        TrainConfig(**identity['train']), RuntimeConfig(**identity['runtime']),
        source=identity['source'], data=identity['data'], environment=identity['environment'],
        phase=identity['phase'], rank=it['rank'], authorization=identity['authorization'], freeze=identity['freeze'])
    if rebuilt != identity: raise RuntimeError('S45 identity no longer matches exact effective implementation')
