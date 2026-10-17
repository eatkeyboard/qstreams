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

ORIGINAL_SOURCE = '2acee91337821e276edd8babccc80b12e9f9e023a0089a1a20f9a639ee57dbdd'
ACCEPTANCE_SHA = 'c2a3edb6353fd2de8d522eede0ea0e2785c41663b1fd4b00d3cc1edad2dd6140'
ANCHOR = '2026-10-01T05:24:11.139456Z'
CLOCK_SHA = 'ad13bb12b8445490e91957aaa9036675192060ac0dd3df34eb8e24748bb3e60b'
R7_PROTOCOL = '74eaaeca254bd4cdefef5a4784d663162ebe8baf7c70e90280ee9dc2fb9e8468'


def protocol_lineage():
    from qstreams_attn_transfer_supplement_run.identity import protocol_lineage as prior
    value = {**prior(), 'protocol/qstreams-attn-transfer-r7.json': file_sha(REPO/'protocol/qstreams-attn-transfer-r7.json')}
    if value['protocol/qstreams-attn-transfer-r7.json'] != R7_PROTOCOL:
        raise RuntimeError('R7 protocol changed')
    return value


def source_manifest():
    from qstreams_attn_transfer_supplement_run.identity import source_manifest as prior_manifest
    prior = prior_manifest()
    if prior['sha256'] != ORIGINAL_SOURCE:
        raise RuntimeError('Accepted144 source93 changed')
    files = dict(prior['files'])
    for package in ('r7', 'r7run'):
        for path in (REPO/'src'/f'qstreams_attn_transfer_{package}').glob('*.py'):
            if path.is_symlink() or REPO not in path.resolve().parents:
                raise RuntimeError('Source escaped allowlist')
            files[path.relative_to(REPO).as_posix()] = file_sha(path)
    files.update(protocol_lineage())
    return {'files': dict(sorted(files.items())), 'sha256': digest(files),
            'preserved_source93': prior['sha256']}


def make_identity(family, mode, model, train, runtime, *, source, data, environment,
                  phase, rank=16, authorization=None, freeze=None):
    model.validate(); train.validate(); runtime.validate(train.batch)
    if (train.variant != core_variant(family) or runtime.compiled or runtime.prefetch != 0 or
            train.context != model.context or phase not in ('cpu_fixture', 'qualification', 'train')):
        raise ValueError('R7 recipe/phase/core variant mismatch')
    if phase != 'cpu_fixture':
        if (model != ModelConfig(layers=16) or train.seed not in SEEDS or
                train.lr != .001 or train.batch != 32 or train.context != 1024 or
                train.steps != STEPS or train.actual_tokens != TARGETS or
                train.weight_decay != .1 or train.clip != 1 or rank != 16 or runtime.micro_batch != 32):
            raise ValueError('Frozen R7 recipe changed')
        runtime.validate(32, scientific=True)
        if not authorization or (phase == 'train' and not freeze):
            raise RuntimeError('R7 resource approval and train freeze required')
    if not source or not data or not environment:
        raise ValueError('Complete bindings required')
    spec = copy.deepcopy(description(model, family, mode, rank))
    body = {'entry_version': VERSION, 'protocol_lineage': protocol_lineage(),
        'accepted144_acceptance_sha256': ACCEPTANCE_SHA,
        'intervention': spec, 'parameters': spec['parameters'],
        'model': asdict(model), 'train': asdict(train), 'runtime': asdict(runtime),
        'source': source, 'data': data, 'environment': environment, 'phase': phase,
        'authorization': authorization, 'freeze': freeze, 'SA1_inherited': False, 'SA2_inherited': False, 'F1_amendments_inherited': False,
        'allocated_bytes': 28*2**30, 'reserved_bytes': 30*2**30}
    return {**body, 'sha256': digest(body)}


def validate_identity(identity):
    if identity.get('sha256') != digest({k:v for k,v in identity.items() if k != 'sha256'}):
        raise RuntimeError('R7 identity checksum mismatch')
    it = identity['intervention']
    rebuilt = make_identity(it['family'], it['mode'], ModelConfig(**identity['model']),
        TrainConfig(**identity['train']), RuntimeConfig(**identity['runtime']),
        source=identity['source'], data=identity['data'], environment=identity['environment'],
        phase=identity['phase'], rank=it['rank'], authorization=identity['authorization'], freeze=identity['freeze'])
    if rebuilt != identity: raise RuntimeError('R7 identity no longer matches exact effective implementation')
