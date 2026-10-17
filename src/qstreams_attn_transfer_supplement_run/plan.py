"""Fifteen micro32 candidates, fifteen measured costs; no old99 re-execution."""
import math
from qstreams_v2_32.config import ModelConfig
from qstreams_attn_transfer.config import STEPS, TARGETS
from qstreams_attn_transfer_run.plan import LIMITS as OLD_LIMITS
from .catalog import CONDITIONS, run_order, description
from .identity import digest, protocol_lineage, ACCEPTANCE_SHA, ANCHOR

LIMITS = {**OLD_LIMITS, 'allocated_bytes':28*2**30, 'reserved_bytes':30*2**30}


def qualification_plan():
    jobs = [{'family':f,'mode':m,'micro_batch':32,'seed':1001,'job_key':f'{f}-{m}-m32'} for f,m in CONDITIONS]
    body = {'schema':'at1-s45-qualification-plan-v1','protocol_lineage':protocol_lineage(),
        'original99_acceptance_sha256':ACCEPTANCE_SHA,'original_anchor':ANCHOR,
        'jobs':jobs,'job_count':15,'selected_full_dev_cost_jobs':15,'production_runs':run_order(),
        'proposed_phase_hours':15,'proposed_total_cap_hours':205,'authorized_cap_hours':None,
        'per_job_wall_limit_seconds':600,'full_dev_wall_limit_seconds':2400,
        'worst_case_worker_hours':15*(600+2400)/3600,'deployment_CPU_IO_review_allowance_hours':2.5,
        'one_attempt_per_declared_job':True,'training_auto_launch':False,
        'selection':'all15 must qualify at eager micro32; failure stops admission, no micro16 fallback',
        'calibration':{'warmup_steps':10,'timed_steps_per_repeat':30,'repeats':3,
            'gradient_windows':[0,32],'numerical_dev_windows':[0,8],
            'dev_prefix_targets':1048576,'final_dev_targets':8388608,
            'diagnostic_windows':list(range(8)),'cache_window':0,'cache_parts':'all1024_and_8x128',
            'resume':'actual complete GPU next update, model/AdamW/RNG/cursor/scheduler',
            'opening':'retained QKV/O/FFN blocks, all single FFN hidden units, LoRA A/B, AttnRes query/norm'},
        'limits':LIMITS,'SA1_CE1_EA1_inherited':False,
        'quote_policy':{'runs':45,'steps':STEPS,'periodic_dev_calls':11,'checkpoint_writes':11,
            'diagnostics':4,'final_audits':1,'full_dev_scores':1,'safety_factor':1.25,'closing_reserve_hours':4},
        'failure_policy':'finite numeric/OOM candidate failure retained; hard identity/data/nonfinite/causal/cache-history/backend/budget stops; no retry/threshold change/group deletion',
        'old99_retraining_rescoring':False,'shutdown':'manual_only','idle_IO_counted':True,
        'clock_reset_or_F1_transfer':False}
    return {**body,'sha256':digest(body)}


def common_runtime(receipts):
    expected = {(f,m,32) for f,m in CONDITIONS}
    index = {(r['family'],r['mode'],r['micro_batch']):r for r in receipts}
    if len(receipts)!=15 or len(index)!=15 or set(index)!=expected:
        raise RuntimeError('Exactly all15 unique micro32 receipts required')
    for row in index.values():
        if row['status']!='passed': raise RuntimeError('S45 common micro32 admission failed')
        times = row['seconds_per_step_repeats']
        if len(times)!=3 or any(not math.isfinite(v) or v<=0 for v in times):
            raise RuntimeError('Three real positive repeats required')
    return 32


def complete_quote(receipts, total_elapsed_hours, backup_seconds_per_byte):
    common_runtime(receipts)
    if (not math.isfinite(total_elapsed_hours) or total_elapsed_hours<0 or
            not math.isfinite(backup_seconds_per_byte) or backup_seconds_per_byte<=0):
        raise ValueError('Actual original-clock elapsed and transfer rate required')
    index={(r['family'],r['mode']):r for r in receipts}; rows=[]
    for job in run_order():
        r=index[job['family'],job['mode']]
        for key in ('dev_prefix_seconds','full_dev_seconds','checkpoint_seconds','diagnostic_seconds','audit_seconds','final_bytes'):
            if not math.isfinite(r[key]) or r[key]<=0: raise ValueError(f'Missing measured cost: {key}')
        parts={'training':STEPS*max(r['seconds_per_step_repeats']),'periodic_dev':11*r['dev_prefix_seconds'],
            'checkpoint':11*r['checkpoint_seconds'],'diagnostics':4*r['diagnostic_seconds'],
            'final_audit':r['audit_seconds'],'full_dev':r['full_dev_seconds'],
            'backup':r['final_bytes']*backup_seconds_per_byte}
        rows.append({**job,'seconds':parts,'total_seconds':sum(parts.values())})
    raw=sum(r['total_seconds'] for r in rows)/3600
    body={'schema':'at1-s45-complete-quote-v1','rows':rows,'micro_batch':32,
        'original_clock_elapsed_hours':total_elapsed_hours,'raw_remaining_hours':raw,
        'safety_factor':1.25,'closing_reserve_hours':4,'required_total_cap_hours':total_elapsed_hours+raw*1.25+4,
        'targets':45*TARGETS,'measurements_sha256':digest(receipts),'backup_seconds_per_byte':backup_seconds_per_byte,
        'resource_authorized':False,'original99_remaining_cost':0}
    return {**body,'sha256':digest(body)}


def storage_estimate():
    n=sum(description(ModelConfig(layers=16),f,m)['parameters'] for f,m in CONDITIONS)
    # Opening snapshots retain non-embedding live weights: bound by another
    # whole FP32 model, in addition to parameters and two Adam moments.
    candidate=n*16; finals=candidate*3
    return {'qualification_tensor_upper_bytes':candidate,'final45_tensor_upper_bytes':finals,
        'qualification_required_bytes':math.ceil(candidate*1.2)+8*2**30,
        'cloud_all_new_required_bytes':math.ceil((candidate+3*finals)*1.2)+8*2**30,
        'local_final_backup_required_bytes':math.ceil(finals*1.2)+8*2**30,
        'basis':'conservative16bytes per parameter including full opening snapshot; no deletion of original99/F1',
        'actual_files_required_before_production':True}
