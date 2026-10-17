"""Prospective bounded qualification and complete-cost arithmetic (no CUDA calls)."""
from __future__ import annotations

import math
from qstreams_attn_transfer.config import FAMILIES, MODES, STEPS, TARGETS, run_order
from qstreams_v2_32.config import ModelConfig
from qstreams_attn_transfer.config import parameter_count
from .identity import PROTOCOL_SHA, digest

LIMITS = {'gradient_relative': .12, 'gradient_absolute_sqrt_n': 2e-6,
          'legacy_gradient_relative': .10, 'gradient_global_relative_l2': .025,
          'logits_relative_l2': .01, 'ce': .0005,
          'allocated_bytes': 26 * 2**30, 'reserved_bytes': 28 * 2**30}


def qualification_plan() -> dict:
    jobs = [{'family': f, 'mode': m, 'micro_batch': micro, 'seed': 1001,
             'job_key': f'{f}-{m}-m{micro}'}
            for micro in (32, 16) for f in FAMILIES for m in MODES]
    body = {'schema': 'at1-qualification-plan-r1', 'protocol_file_sha256': PROTOCOL_SHA,
        'jobs': jobs, 'job_count': 66, 'selected_full_dev_cost_jobs': 33, 'production_runs': run_order(),
        'proposed_cap_hours': 6, 'authorized_cap_hours': None,
        'per_job_wall_limit_seconds': 600, 'include_idle_and_IO_in_phase_cap': True,
        'one_attempt_per_declared_job': True, 'scientific_retry': False,
        'calibration': {'warmup_steps': 10, 'timed_steps_per_repeat': 30, 'repeats': 3,
            'effective_batch': 32, 'fixed_train_windows': [0, 3200],
            'gradient_windows': [0, 32], 'numerical_dev_windows': [0, 8],
            'dev_prefix_targets': 1048576, 'final_dev_targets': 8388608,
            'diagnostic_windows': list(range(8)), 'cache_window': 0,
            'cache_parts': 'all1024tokens_and_8x128chunks',
            'CE_reference': 'same-state eager fp32; FP64 component formulas covered by CPU tests',
            'gradient_reference': 'same-state eager bf16 micro1',
            'checkpoint': 'full model/optimizer/RNG/cursor save plus verified reload',
            'gpu_resume': 'compare next effective update against uninterrupted copy; same state and data'},
        'limits': LIMITS, 'execution_CE1_EA1_amendments_inherited': False,
        'failures': 'nonfinite/source/data/causal/backend/budget stop phase; bounded OOM and finite numeric failures remain failed candidate receipts; no silent retry',
        'selection': 'all33 must pass the same eager micro; among common candidates minimize summed conservative step times; ties prefer32',
        'quote_policy': {'safety_factor': 1.25, 'closing_cpu_backup_reserve_hours': 4,
            'train_runs': 99, 'validation_calls_per_run': 11, 'full_checkpoint_writes_per_run': 11,
            'diagnostics_per_run': 4, 'final_audits_per_run': 1, 'full_dev_scores_per_run': 1,
            'timing_statistic': 'max of three repeats, no model/seed outcome selection',
            'backup': '99 finals; local second SHA; old data/weights not retransferred'},
        'needs_explicit_resource_approval': True, 'F1_hours_transferred': 0,
        'training_auto_launch': False, 'manual_shutdown_only': True}
    return {**body, 'sha256': digest(body)}


def common_runtime(receipts: list[dict]) -> int:
    expected = {(f, m, micro) for micro in (32, 16) for f in FAMILIES for m in MODES}
    index = {(r['family'], r['mode'], r['micro_batch']): r for r in receipts}
    if len(index) != len(receipts) or set(index) != expected:
        raise RuntimeError('All66 unique candidate receipts required; no missing/deleted condition')
    choices = []
    for micro in (32, 16):
        group = [index[f, m, micro] for f in FAMILIES for m in MODES]
        if all(r['status'] == 'passed' for r in group):
            choices.append((sum(max(r['seconds_per_step_repeats']) for r in group), -micro))
    if not choices:
        raise RuntimeError('No single common qualified runtime for all33 conditions')
    return -min(choices)[1]


def complete_quote(receipts: list[dict], qualification_elapsed_hours: float,
                   backup_seconds_per_byte: float) -> dict:
    if qualification_elapsed_hours < 0 or backup_seconds_per_byte <= 0:
        raise ValueError('Measured qualification elapsed and backup rate required')
    micro = common_runtime(receipts)
    selected = {(r['family'], r['mode']): r for r in receipts if r['micro_batch'] == micro}
    rows = []
    for row in run_order():
        r = selected[row['family'], row['mode']]
        fields = ['seconds_per_step_repeats', 'dev_prefix_seconds', 'full_dev_seconds',
                  'checkpoint_seconds', 'diagnostic_seconds', 'audit_seconds', 'final_bytes']
        for key in fields:
            values = r[key] if isinstance(r[key], list) else [r[key]]
            if not values or any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError(f'Missing/nonpositive measured cost: {key}')
        parts = {'training': STEPS * max(r['seconds_per_step_repeats']),
            'periodic_dev': 11 * r['dev_prefix_seconds'], 'checkpoint': 11 * r['checkpoint_seconds'],
            'diagnostics': 4 * r['diagnostic_seconds'], 'final_audit': r['audit_seconds'],
            'full_dev': r['full_dev_seconds'], 'backup': r['final_bytes'] * backup_seconds_per_byte}
        rows.append({**row, 'seconds': parts, 'total_seconds': sum(parts.values())})
    raw = sum(row['total_seconds'] for row in rows) / 3600
    total = qualification_elapsed_hours + 1.25 * raw + 4
    body = {'schema': 'at1-complete-quote-r1', 'micro_batch': micro,
            'qualification_elapsed_hours': qualification_elapsed_hours, 'raw_remaining_hours': raw,
            'safety_factor': 1.25, 'closing_cpu_backup_reserve_hours': 4,
            'total_hours_including_qualification': total, 'rows': rows,
            'targets': 99 * TARGETS, 'resource_authorized': False, 'F1_hours_transferred': 0,
            'measurements_sha256': digest(receipts), 'backup_seconds_per_byte': backup_seconds_per_byte}
    return {**body, 'sha256': digest(body)}


def storage_estimate() -> dict:
    # FP32 parameters + two FP32 Adam moments; save rolling2+final for all99.
    parameters = sum(parameter_count(ModelConfig(layers=16), f, m) for f in FAMILIES for m in MODES)
    finals = parameters * 3 * 12
    qualification = parameters * 2 * 12
    return {'final_tensor_bytes_99': finals, 'rolling2_and_final_tensor_bytes': finals * 3,
        'with_20percent_envelope_and_8GiB_reserve': math.ceil(finals * 3 * 1.2) + 8 * 2**30,
        'qualification_tensor_bytes_66': qualification,
        'qualification_with_20percent_and_8GiB_reserve': math.ceil(qualification * 1.2) + 8 * 2**30,
        'all_AT1_with_qualification_20percent_and_8GiB_reserve': math.ceil((finals * 3+qualification) * 1.2) + 8 * 2**30,
        'basis': 'analytic tensor inventory, excludes existing F1 occupancy; no deletion assumed',
        'measured_file_sizes_required_before_training': True}
