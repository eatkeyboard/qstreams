"""One new Full AttnRes attempt, then only the fifteen missing cost tasks."""
from pathlib import Path
import argparse
import functools
import subprocess
import sys
import time
import traceback
import torch
from qstreams_attn_transfer_s45mr1 import control as previous, runtime as mr1
from qstreams_attn_transfer_supplement_run import qualification as old, state as old_state
from qstreams_attn_transfer_supplement_run.identity import file_sha
from qstreams_attn_transfer_supplement_run.plan import qualification_plan, common_runtime
from qstreams_attn_transfer_supplement_run.storage import read_json, write_json, writer, utc
from . import runtime as r

OLD_SOURCE, PLAN = previous.OLD_SOURCE, previous.PLAN
MR1_AUTH = '83cc3560677a9336826779a2615439f7a6e456ba41753c3c7925ada8a19843d1'
PROPOSAL_FILE = 'e351f3ea508fb4b62cdf0761a8b15850806c55bdf5c0c3b0efb4601eb33dec6d'

def guard(root, authorization, expected_sha):
    r.APPROVED.set(None)
    if file_sha(authorization) != expected_sha:
        raise RuntimeError('MR2 approval SHA changed')
    a = read_json(authorization)
    if (a.get('approved') is not True or a.get('human_authorization') != '补测一下' or
            a.get('project') != 'qstreams-s45mr2' or a.get('source') != r.manifest()['sha256'] or
            a.get('policy') != r.policy() or a.get('proposal_file_sha256') != PROPOSAL_FILE or
            a.get('old_source') != OLD_SOURCE or a.get('plan_sha256') != PLAN or
            a.get('MR1_authorization_sha256') != MR1_AUTH or a.get('replacement_indices') != [7] or
            a.get('candidate_seconds') != 600 or a.get('full_dev_seconds') != 2400 or
            a.get('cap_hours') != 205 or a.get('phase_cap_hours') != 15 or
            a.get('phase_start') != '2026-10-08T02:29:13.706115+00:00' or
            a.get('automatic_train45_authorized') is not False or a.get('automatic_retry') is not False or
            a.get('allocated_bytes') != 28*2**30 or a.get('reserved_bytes') != 30*2**30):
        raise RuntimeError('No matching bounded MR2 approval')
    prior_auth = read_json(Path(a['MR1_authorization']))
    if a['old_root'] != prior_auth['old_root'] or a['data_binding_sha256'] != prior_auth['data_binding_sha256']:
        raise RuntimeError('MR2 old inputs differ from MR1')
    g = previous.guard(root, Path(a['MR1_authorization']), MR1_AUTH)
    if (Path(a['MR1_root'])/'writer.lock').exists():
        raise RuntimeError('MR1 writer has not released')
    for name, h in a['MR1_fixed_inputs'].items():
        if file_sha(Path(a['MR1_root'])/name) != h:
            raise RuntimeError('MR1 receipt changed: '+name)
    for name, s in a['MR1_checkpoint_stats'].items():
        st = (Path(a['MR1_root'])/name).stat()
        if (st.st_size, st.st_mtime_ns) != (s['size'], s['mtime_ns']):
            raise RuntimeError('Qualified MR1 GR checkpoint stat changed')
    r.APPROVED.set(expected_sha)
    return g

class FailureContext:
    """CPU bookkeeping only; query existing CUDA counters when a failure is saved."""
    def __init__(self):
        self.stage = 'preflight'; self.completed_training_step = 0; self.attempted_training_step = None
        self.train_calls = 0

    def wrap(self, stage, function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            self.stage = stage
            return function(*args, **kwargs)
        return call

    def train(self, *args, **kwargs):
        self.stage = 'training_or_next_update_restore'
        step = int(args[5] if len(args) > 5 else kwargs['step'])
        self.attempted_training_step = step + 1
        value = old.train_step(*args, **kwargs)
        self.completed_training_step = step + 1; self.train_calls += 1
        return value

    def snapshot(self):
        value = {'stage': self.stage, 'completed_training_step': self.completed_training_step,
                 'attempted_training_step': self.attempted_training_step, 'successful_train_calls': self.train_calls,
                 'traceback': traceback.format_exc(), 'allocated_cap_bytes': 28*2**30, 'reserved_cap_bytes': 30*2**30}
        if torch.cuda.is_initialized():
            value.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         current_allocated_bytes=torch.cuda.memory_allocated(),
                         current_reserved_bytes=torch.cuda.memory_reserved())
        return value

    def write(self, path, value, **kwargs):
        if Path(path).name == 'hard-failure.json' or value.get('status') == 'oom':
            value = {**value, 'failure_context': self.snapshot()}
        return write_json(path, value, **kwargs)

def candidate(root, authorization, auth_sha, binding, index):
    if index != 7: raise RuntimeError('Only one newly authorized Full AttnRes candidate may run')
    a = read_json(authorization); key = qualification_plan()['jobs'][index]['job_key']
    if read_json(Path(a['MR1_root'])/'qualification'/key/'result.json')['status'] != 'oom':
        raise RuntimeError('The bound MR1 resource failure must be preserved')
    context = FailureContext()
    function = mr1.bind_function(old.run_candidate, _guard=guard, make_identity=r.make_identity,
        build_model=context.wrap('model_construction', r.build_model),
        checkpoint=context.wrap('checkpoint_state', r.checkpoint),
        save_checkpoint=context.wrap('checkpoint_save', old.save_checkpoint),
        restore=context.wrap('checkpoint_restore', r.restore),
        train_step=context.train, write_json=context.write, memory_check=r.memory_check,
        backend_receipt=context.wrap('training_backend', old.backend_receipt),
        inference_backend_receipt=context.wrap('inference_backend', old.inference_backend_receipt),
        audit=context.wrap('numerical_private_copies', r.audit),
        score=context.wrap('one_M_dev', old.score), measure=context.wrap('description_diagnostic', old.measure))
    return function(root, authorization, auth_sha, binding, index)

def candidate_folder(root, a, index, job):
    base = root if index == 7 else Path(a['MR1_root'] if index == 4 else a['old_root'])
    return base/'qualification'/job['job_key']

def effective(root, a):
    rows = []
    for i, job in enumerate(qualification_plan()['jobs']):
        folder = candidate_folder(root, a, i, job)
        row, identity = read_json(folder/'result.json'), read_json(folder/'identity.json')
        if (row['status'] != 'passed' or row['identity_sha256'] != identity['sha256'] or
                any(row[k] != job[k] for k in job) or row['plan_sha256'] != PLAN):
            raise RuntimeError('All fifteen exact candidates must qualify')
        (r.inner_identity if i == 7 else mr1.original_identity if i == 4 else old_state.validate_identity)(identity)
        rows.append({**row, 'candidate_folder': str(folder), 'MR2_replacement': i == 7,
                     'MR1_replacement': i == 4, 'result_file_sha256': file_sha(folder/'result.json')})
    if common_runtime(rows) != 32: raise RuntimeError('Common eager micro32 required')
    return rows

def full_dev(root, authorization, auth_sha, binding_path, index):
    g = guard(root, authorization, auth_sha); a = read_json(authorization)
    if not 0 <= index < 15: raise ValueError('Invalid timing index')
    rows = effective(root, a)
    if rows != read_json(root/'qualification-summary.json')['receipts']:
        raise RuntimeError('Effective receipt inventory changed')
    row = rows[index]; folder = Path(row['candidate_folder'])
    output = root/'full-dev'/row['job_key']; output.mkdir(parents=True, exist_ok=False)
    if file_sha(binding_path) != a['data_binding_sha256']: raise RuntimeError('Data binding changed')
    binding = old.validate_binding(binding_path); identity = read_json(folder/'identity.json')
    old.require_gpu(); old.configure_numerics(1001, 'cuda'); torch.cuda.reset_peak_memory_stats()
    builder = r.build_model if index == 7 else mr1.build_model if index == 4 else old_state.build_model
    model = builder(identity, 'cuda')
    if file_sha(folder/'checkpoint.pt') != row['checkpoint_sha256']:
        raise RuntimeError('Timing checkpoint body differs from receipt')
    state = old.load_checkpoint(folder/'checkpoint.pt')
    expected = r.FORMAT if index == 7 else 'at1-s45mr1-full-state-v1' if index == 4 else 'at1-supplement45-full-state-v1'
    if state['identity'] != identity or state['format'] != expected:
        raise RuntimeError('Timing identity/format changed')
    model.load_state_dict(state['model'], strict=True); del state
    with old.observational(model):
        value = old.score(model, old.BatchStream(old.dataset(binding, 'dev', 8388608), 0, 1, shuffle=False),
                          ledger=g, phase='qualification')
    g.check(); r.memory_check()
    if value['tokens'] != 8388608: raise RuntimeError('Fixed full8M incomplete')
    result = {'seconds': value['seconds'], 'tokens': value['tokens'], 'at': utc(),
        'purpose': 'qualification timing only, not a final-trained-model result',
        'identity_sha256': identity['sha256'], 'checkpoint_sha256': row['checkpoint_sha256'],
        'candidate_result_sha256': row['result_file_sha256'], 'MR2_replacement': index == 7, 'MR1_replacement': index == 4,
        'operation_source_sha256': r.manifest()['sha256'], 'authorization_sha256': auth_sha,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()}
    write_json(output/'cost.json', result, exclusive=True)
    return result

def _worker(action, root, auth, auth_sha, binding, index, g):
    timeout = min(600 if action == 'candidate' else 2400, g.remaining_seconds())
    command = [sys.executable, '-B', '-m', 'qstreams_attn_transfer_s45mr2_run', action,
        '--root', str(root), '--authorization', str(auth), '--authorization-sha', auth_sha,
        '--binding', str(binding), '--index', str(index)]
    write_json(root/'active.json', {'action': action, 'index': index, 'at': utc(), 'timeout_seconds': timeout})
    with (root/f'{action}-{index:02d}.log').open('xb') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode: raise RuntimeError(f'MR2 worker failed {action}/{index}; no retry')

def control(root, auth, auth_sha, binding):
    g = guard(root, auth, auth_sha); a = read_json(auth)
    if (root/'control-start.json').exists(): raise FileExistsError('MR2 already dispatched')
    with writer(root, 's45mr2-qualification'):
        write_json(root/'control-start.json', {'at': utc(), 'source': r.manifest(),
            'authorization_sha256': auth_sha, 'replacements': [7]}, exclusive=True)
        try:
            g.check(); _worker('candidate', root, auth, auth_sha, binding, 7, g)
            rows = effective(root, a)
            write_json(root/'qualification-summary.json', {'receipts': rows, 'micro_batch': 32, 'at': utc(),
                'original_failures_preserved': True, 'automatic_train45_authorized': False}, exclusive=True)
            for i in range(15):
                g.check(); _worker('full-dev', root, auth, auth_sha, binding, i, g)
                rows[i] = {**rows[i], 'full_dev_seconds': read_json(root/'full-dev'/rows[i]['job_key']/'cost.json')['seconds']}
            final = {'at': utc(), 'status': 'qualification_and_measured_cost_inputs_complete', 'receipts': rows,
                'micro_batch': 32, 'source': r.manifest()['sha256'], 'authorization_sha256': auth_sha,
                'qualification_elapsed_hours': (time.time()-g.start.timestamp())/3600, 'automatic_train45_authorized': False}
            write_json(root/'qualification-cost-inputs.json', final, exclusive=True)
            return final
        except BaseException as exc:
            write_json(root/'controller-stop.json', {'at': utc(), 'error': type(exc).__name__+': '+str(exc),
                'traceback': traceback.format_exc(), 'automatic_retry': False}, exclusive=True)
            raise

def main():
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['control', 'candidate', 'full-dev'])
    for field in ('root', 'authorization', 'binding'): p.add_argument('--'+field, required=True, type=Path)
    p.add_argument('--authorization-sha', required=True); p.add_argument('--index', type=int)
    a = p.parse_args()
    if a.action == 'control': control(a.root, a.authorization, a.authorization_sha, a.binding)
    elif a.action == 'candidate': candidate(a.root, a.authorization, a.authorization_sha, a.binding, a.index)
    else: full_dev(a.root, a.authorization, a.authorization_sha, a.binding, a.index)
