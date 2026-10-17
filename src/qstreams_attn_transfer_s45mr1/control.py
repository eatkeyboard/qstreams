"""Only two authorized replacements, then fifteen missing full-dev costs."""
from pathlib import Path
import argparse
import subprocess
import sys
import time
import traceback
import torch
from qstreams_attn_transfer_supplement_run import qualification as old
from qstreams_attn_transfer_supplement_run import state as old_state
from qstreams_attn_transfer_supplement_run.identity import file_sha, source_manifest
from qstreams_attn_transfer_supplement_run.plan import qualification_plan, common_runtime
from qstreams_attn_transfer_supplement_run.resources import ResourceGuard
from qstreams_attn_transfer_supplement_run.storage import read_json, write_json, writer, utc
from . import runtime as r

OLD_SOURCE = '2acee91337821e276edd8babccc80b12e9f9e023a0089a1a20f9a639ee57dbdd'
OLD_AUTH = '5a6775748ebb830002ea449be968894c22ac793e66e89dfe8a7b1ba7ee6ad504'
PLAN = '929e1198e5f6c67090e1d96c13ff84724bc6f7e3cec25ad1fcac37995d4577b4'
REPLACEMENTS = (4, 7)


def guard(root, authorization, expected_sha):
    if file_sha(authorization) != expected_sha:
        raise RuntimeError('MR1 approval SHA changed')
    a = read_json(authorization)
    if (a.get('approved') is not True or not a.get('human_authorization') or
        a.get('project') != 'qstreams-s45mr1' or a.get('automatic_train45_authorized') is not False or
        a.get('source') != r.manifest()['sha256'] or a.get('old_source') != OLD_SOURCE or
        a.get('old_authorization_sha256') != OLD_AUTH or a.get('plan_sha256') != PLAN or
        a.get('replacement_indices') != list(REPLACEMENTS) or a.get('cap_hours') != 205 or
        a.get('phase_cap_hours') != 15 or a.get('phase_start') != '2026-10-08T02:29:13.706115+00:00' or
        a.get('allocated_bytes') != 28*2**30 or a.get('reserved_bytes') != 30*2**30 or
        a.get('policy') != {f: r.policy(f) for f in ('GR', 'ATTNRES_FULL')}):
        raise RuntimeError('MR1 approval does not match the bounded resource repair')
    if source_manifest()['sha256'] != OLD_SOURCE or qualification_plan()['sha256'] != PLAN:
        raise RuntimeError('Frozen source93 or plan changed')
    base = read_json(Path(a['old_authorization']))
    if base['phase_start'] != a['phase_start'] or base['cap_hours'] != 205 or base['phase_cap_hours'] != 15:
        raise RuntimeError('Original phase or total budget changed')
    g = ResourceGuard(root, Path(a['old_authorization']), OLD_AUTH,
                      source=OLD_SOURCE, plan_sha=PLAN, phase='qualification')
    for p in base['prior_writer_locks'] + [str(Path(a['old_root'])/'writer.lock')]:
        if Path(p).exists(): raise RuntimeError('Prior writer is still active')
    for name, h in a['fixed_inputs'].items():
        if file_sha(Path(a['old_root'])/name) != h:
            raise RuntimeError('Bound old S45 receipt changed: '+name)
    for name, s in a['checkpoint_stats'].items():
        st = (Path(a['old_root'])/name).stat()
        if (st.st_size, st.st_mtime_ns) != (s['size'], s['mtime_ns']):
            raise RuntimeError('Previously qualified checkpoint stat changed')
    if a['data_binding_sha256'] != base['data_binding_sha256']:
        raise RuntimeError('Data binding differs from original S45')
    return g


_candidate = r.bind_function(old.run_candidate, _guard=guard, make_identity=r.make_identity,
    build_model=r.build_model, checkpoint=r.checkpoint, restore=r.restore, audit=r.audit,
    memory_check=r.memory_check)


def candidate(root, authorization, auth_sha, binding, index):
    if index not in REPLACEMENTS: raise RuntimeError('Only the two explicitly approved replacements may run')
    a = read_json(authorization); job = qualification_plan()['jobs'][index]
    original = read_json(Path(a['old_root'])/'qualification'/job['job_key']/'result.json')
    if original['status'] != 'oom': raise RuntimeError('Only original resource failures are replaceable')
    return _candidate(root, authorization, auth_sha, binding, index)


def effective(root, a):
    rows = []
    for i, job in enumerate(qualification_plan()['jobs']):
        folder = (root if i in REPLACEMENTS else Path(a['old_root']))/'qualification'/job['job_key']
        row = read_json(folder/'result.json'); identity = read_json(folder/'identity.json')
        if (row['status'] != 'passed' or row['identity_sha256'] != identity['sha256'] or
            any(row[k] != job[k] for k in job) or row['plan_sha256'] != PLAN):
            raise RuntimeError('All fifteen exact candidates must qualify')
        if i in REPLACEMENTS: r.original_identity(identity)
        else: old_state.validate_identity(identity)
        rows.append({**row, 'candidate_folder': str(folder), 'MR1_replacement': i in REPLACEMENTS,
                     'result_file_sha256': file_sha(folder/'result.json')})
    if common_runtime(rows) != 32: raise RuntimeError('Common eager micro32 required')
    return rows


def full_dev(root, authorization, auth_sha, binding_path, index):
    g = guard(root, authorization, auth_sha); a = read_json(authorization)
    if not 0 <= index < 15: raise ValueError('Invalid timing index')
    rows = effective(root, a); summary = read_json(root/'qualification-summary.json')
    if rows != summary['receipts']: raise RuntimeError('Effective receipt inventory changed')
    row = rows[index]; folder = Path(row['candidate_folder'])
    output = root/'full-dev'/row['job_key']; output.mkdir(parents=True, exist_ok=False)
    if file_sha(binding_path) != a['data_binding_sha256']: raise RuntimeError('Data binding changed')
    binding = old.validate_binding(binding_path)
    identity = read_json(folder/'identity.json')
    old.require_gpu(); old.configure_numerics(1001, 'cuda'); torch.cuda.reset_peak_memory_stats()
    model = (r.build_model if index in REPLACEMENTS else old_state.build_model)(identity, 'cuda')
    if file_sha(folder/'checkpoint.pt') != row['checkpoint_sha256']:
        raise RuntimeError('Timing checkpoint body differs from receipt')
    state = old.load_checkpoint(folder/'checkpoint.pt')
    expected_format = 'at1-s45mr1-full-state-v1' if index in REPLACEMENTS else 'at1-supplement45-full-state-v1'
    if state['identity'] != identity or state['format'] != expected_format:
        raise RuntimeError('Timing identity/format changed')
    model.load_state_dict(state['model'], strict=True)
    del state
    with old.observational(model):
        value = old.score(model, old.BatchStream(old.dataset(binding, 'dev', 8388608), 0, 1, shuffle=False),
                          ledger=g, phase='qualification')
    g.check(); r.memory_check()
    if value['tokens'] != 8388608: raise RuntimeError('Fixed full8M was not completed')
    result = {'seconds': value['seconds'], 'tokens': value['tokens'], 'at': utc(),
        'purpose': 'qualification timing only, not a final-trained-model result',
        'identity_sha256': identity['sha256'], 'checkpoint_sha256': row['checkpoint_sha256'],
        'candidate_result_sha256': row['result_file_sha256'], 'MR1_replacement': index in REPLACEMENTS,
        'operation_source_sha256': r.manifest()['sha256'], 'authorization_sha256': auth_sha,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    write_json(output/'cost.json', result, exclusive=True)
    return result


def _worker(action, root, auth, auth_sha, binding, i, g):
    timeout = min(600 if action == 'candidate' else 2400, g.remaining_seconds())
    command = [sys.executable, '-B', '-m', 'qstreams_attn_transfer_s45mr1', action,
        '--root', str(root), '--authorization', str(auth), '--authorization-sha', auth_sha,
        '--binding', str(binding), '--index', str(i)]
    write_json(root/'active.json', {'action': action, 'index': i, 'at': utc(), 'timeout_seconds': timeout})
    with (root/f'{action}-{i:02d}.log').open('xb') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode: raise RuntimeError(f'MR1 worker failed {action}/{i}, no retry')


def control(root, auth, auth_sha, binding):
    g = guard(root, auth, auth_sha); a = read_json(auth)
    if (root/'control-start.json').exists(): raise FileExistsError('MR1 has already been dispatched')
    with writer(root, 's45mr1-qualification'):
        write_json(root/'control-start.json', {'at': utc(), 'source': r.manifest(),
            'authorization_sha256': auth_sha, 'replacements': list(REPLACEMENTS)}, exclusive=True)
        try:
            for i in REPLACEMENTS:
                g.check(); _worker('candidate', root, auth, auth_sha, binding, i, g)
            rows = effective(root, a)
            write_json(root/'qualification-summary.json', {'receipts': rows, 'micro_batch': 32,
                'at': utc(), 'original_failures_preserved': True, 'automatic_train45_authorized': False}, exclusive=True)
            for i in range(15):
                g.check(); _worker('full-dev', root, auth, auth_sha, binding, i, g)
                timing = read_json(root/'full-dev'/rows[i]['job_key']/'cost.json')
                rows[i] = {**rows[i], 'full_dev_seconds': timing['seconds']}
            final = {'at': utc(), 'status': 'qualification_and_measured_cost_inputs_complete',
                'receipts': rows, 'micro_batch': 32, 'original_source': OLD_SOURCE,
                'source': r.manifest()['sha256'], 'authorization_sha256': auth_sha,
                'qualification_elapsed_hours': (time.time()-g.start.timestamp())/3600,
                'automatic_train45_authorized': False}
            write_json(root/'qualification-cost-inputs.json', final, exclusive=True)
            return final
        except BaseException as exc:
            write_json(root/'controller-stop.json', {'at': utc(), 'error': type(exc).__name__+': '+str(exc),
                'traceback': traceback.format_exc(), 'automatic_retry': False}, exclusive=True)
            raise


def main():
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['control','candidate','full-dev'])
    for field in ('root','authorization','binding'): p.add_argument('--'+field, required=True, type=Path)
    p.add_argument('--authorization-sha', required=True); p.add_argument('--index', type=int)
    a = p.parse_args()
    if a.action == 'control': control(a.root,a.authorization,a.authorization_sha,a.binding)
    elif a.action == 'candidate': candidate(a.root,a.authorization,a.authorization_sha,a.binding,a.index)
    else: full_dev(a.root,a.authorization,a.authorization_sha,a.binding,a.index)
