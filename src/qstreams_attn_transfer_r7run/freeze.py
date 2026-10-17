"""Production training remains locked until full new qualification and budget."""
from .identity import digest, protocol_lineage, ACCEPTANCE_SHA
from .catalog import run_order
from .plan import common_runtime, qualification_plan, complete_quote


def validate_freeze(value,identity,guard):
    expected={'schema':'at1-r7-production-freeze-v1','protocol_lineage':protocol_lineage(),
        'accepted144_acceptance_sha256':ACCEPTANCE_SHA,'source':identity['source'],
        'run_order':run_order(),'authorization_sha256':guard.authorization,
        'plan_sha256':qualification_plan()['sha256'],
        'data_binding_file_sha256':identity['data'].get('binding_file_sha256'),
        'allocated_bytes':28*2**30,'reserved_bytes':30*2**30,'micro_batch':32,'SA1_inherited':False,
        'SA2_inherited':False,'cap_hours':290}
    if any(value.get(k)!=v for k,v in expected.items()) or guard.source!=identity['source']:
        raise RuntimeError('R7 freeze binding incomplete')
    receipts=value['qualification_receipts']
    if common_runtime(receipts)!=identity['runtime']['micro_batch']: raise RuntimeError('Unqualified runtime')
    q=value['complete_quote']
    if q!=complete_quote(receipts,q['original_clock_elapsed_hours'],q['backup_seconds_per_byte']):
        raise RuntimeError('Full18 measured quote differs')
    if q['required_total_cap_hours']>guard.cap_hours: raise RuntimeError('Insufficient total cap')
    for key in ('source_bound_CPU_passed','all_final_audits_before_final_dev','storage_coverage_passed','resource_coverage_passed'):
        if value.get(key) is not True: raise RuntimeError('Incomplete production prerequisites')
    it=identity['intervention']; row={'family':it['family'],'mode':it['mode'],'seed':identity['train']['seed'],
        'condition':it['family']+'_'+it['mode']}
    if row not in run_order(): raise RuntimeError('Run outside R7 order')
