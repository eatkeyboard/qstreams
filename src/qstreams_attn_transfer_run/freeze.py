"""Production admission stays unavailable until measured qualification and budget exist."""
from __future__ import annotations

from qstreams_attn_transfer.config import run_order
from .identity import PROTOCOL_SHA, digest
from .plan import common_runtime, qualification_plan


def validate_freeze(value: dict, identity: dict, guard: object) -> None:
    if (value.get('schema') != 'at1-production-freeze-r1' or
        value.get('protocol_file_sha256') != PROTOCOL_SHA or
        value.get('source') != identity['source'] or value.get('source') != guard.source or
        value.get('run_order') != run_order() or
        value.get('authorization_sha256') != guard.authorization or
        value.get('plan_sha256') != qualification_plan()['sha256'] or
        value.get('data_binding_file_sha256') != identity['data'].get('binding_file_sha256')):
        raise RuntimeError('AT1 production freeze binding is incomplete')
    receipts = value['qualification_receipts']
    micro = common_runtime(receipts)
    if identity['runtime']['micro_batch'] != micro or value.get('micro_batch') != micro:
        raise RuntimeError('Runtime differs from common qualified candidate')
    quote = value['complete_quote']
    if quote.get('sha256') != digest({k: v for k, v in quote.items() if k != 'sha256'}):
        raise RuntimeError('Complete quote hash differs')
    if quote.get('measurements_sha256') != digest(receipts) or len(quote.get('rows', [])) != 99:
        raise RuntimeError('Measured99 quote must bind all candidate receipts')
    if (value.get('source_bound_CPU_passed') is not True or
        value.get('all_final_audits_before_final_dev') is not True or
        value.get('storage_coverage_passed') is not True or
        value.get('resource_coverage_passed') is not True):
        raise RuntimeError('Missing production resource/CPU/admission prerequisites')
    row = {'seed': identity['train']['seed'],
           'family': identity['intervention']['family'], 'mode': identity['intervention']['mode'],
           'condition': identity['intervention']['family']+'_'+identity['intervention']['mode']}
    if row not in value['run_order']:
        raise RuntimeError('Run is outside fixed99 scope')
