"""CX1: authorized cost-only continuation; immutable AT1 science, original clock.

The controller leaves candidates to the original parent. At its last candidate
it suspends only that parent, waits for the worker's published result and exit,
then interrupts the parent so its writer context releases the lock. It never
repeats a candidate or an attempted cost job.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time

SCIENCE = '63afdc7839fc364a8ddff92697e80a828701868e19d9b5c4c50d329dba87c871'
PLAN = '0c619ef66525824c3d26d5b7e7d038c6eaf00957ccf1a4fcaceeba1b7a12cd1b'
OLD_AUTH = '0ebbb8b94fae8b7b1f9056d95761cf55fa94381af4a7562fd6a7546cc3feb81a'
CLOCK = 'ad13bb12b8445490e91957aaa9036675192060ac0dd3df34eb8e24748bb3e60b'
DATA = '188bc492598b0f3ac047fd89120ee867e633f69e46bb162b8da929d9801ac269'
START = datetime.fromisoformat('2026-10-01T05:24:11.139456+00:00')
PROPOSAL = 'ffed656bdba649a6644779658276a2c0e6a167f5a61d51ddd93d6ec6e23f83ae'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='ascii') as stream:
        json.dump(value, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def validate_resource_authority(auth, clock):
    expected = {'schema': 'at1-cost-extension-cx1', 'approved': True,
                'original_source': SCIENCE, 'original_plan': PLAN,
                'original_authorization_sha256': OLD_AUTH, 'original_clock_sha256': CLOCK,
                'data_binding_sha256': DATA, 'resource_proposal_sha256': PROPOSAL,
                'total_cap_hours': 15, 'candidate_watchdog_seconds': 600,
                'full_dev_watchdog_seconds': 2400, 'F1_hours_transferred': 0,
                'clock_reset': False, 'idle_exclusions': False,
                'production_training_authorized': False, 'scientific_retry': False}
    if any(auth.get(k) != v for k, v in expected.items()) or not auth.get('human_authorization'):
        raise RuntimeError('Supplemental authorization does not match approved CX1 scope')
    if (datetime.fromisoformat(clock['start']) != START or clock.get('cap_hours') != 6
            or clock.get('authorization') != OLD_AUTH or clock.get('source') != SCIENCE
            or clock.get('plan_sha256') != PLAN or clock.get('F1_hours_transferred') != 0):
        raise RuntimeError('Original clock or authorization changed')


class ExtendedClock:
    def __init__(self, auth, clock):
        validate_resource_authority(auth, clock)
        self.start = START
        self.initial = (datetime.now(timezone.utc) - START).total_seconds()
        self.monotonic_start = time.monotonic()
        if self.initial < 0:
            raise RuntimeError('Clock predates original qualification start')
        self.check()

    def elapsed(self):
        return max((datetime.now(timezone.utc) - self.start).total_seconds(),
                   self.initial + time.monotonic() - self.monotonic_start)

    def remaining_seconds(self):
        return 15 * 3600 - self.elapsed()

    def check(self, *_args, reserve_seconds=0):
        if self.remaining_seconds() <= reserve_seconds:
            raise RuntimeError('Original-anchor15h limit exhausted; no automatic extension')


def verified_context(authorization, expected_sha):
    from qstreams_attn_transfer_run.identity import source_manifest
    from qstreams_attn_transfer_run.data import validate_binding
    from qstreams_attn_transfer_run.qualification import verify_f1_acceptance
    if sha(authorization) != expected_sha:
        raise RuntimeError('CX1 authorization SHA changed')
    auth = read(authorization)
    root = Path(auth['original_artifacts']); extension = Path(auth['extension_artifacts'])
    for name, expected in [('authorization.json', OLD_AUTH), ('qualification-clock.json', CLOCK),
                           ('data-binding.json', DATA)]:
        if sha(root / name) != expected:
            raise RuntimeError(f'Original binding changed: {name}')
    clock = read(root / 'qualification-clock.json')
    guard = ExtendedClock(auth, clock)
    manifest_path = Path(auth['extension_source']) / 'source-manifest.json'
    if sha(manifest_path) != auth['extension_manifest_sha256']:
        raise RuntimeError('CX1 source manifest changed')
    for name, expected in read(manifest_path)['files'].items():
        p = Path(auth['extension_source']) / name
        if p.is_symlink() or sha(p) != expected:
            raise RuntimeError(f'CX1 source changed: {name}')
    if source_manifest()['sha256'] != SCIENCE:
        raise RuntimeError('Original scientific source changed')
    old = read(root / 'authorization.json')
    verify_f1_acceptance(Path(old['f1_acceptance_path']), old['f1_acceptance_sha256'])
    if any(Path(p).exists() for p in old['prior_writer_locks']):
        raise RuntimeError('Prior F1 writer still active')
    binding = validate_binding(root / 'data-binding.json')
    return auth, root, extension, guard, binding


def process_info(pid):
    path = Path('/proc') / str(pid)
    try:
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        command = (path / 'cmdline').read_bytes().split(b'\0')
        return {'pid': pid, 'state': fields[0], 'ppid': int(fields[1]),
                'start_ticks': int(fields[19]), 'exit_code': int(fields[49]),
                'argv': [s.decode() for s in command if s]}
    except FileNotFoundError:
        return None


def live(pid):
    info = process_info(pid)
    return info is not None and info['state'] not in ('Z', 'X')


def parent_matches(auth):
    info = process_info(auth['original_parent_pid'])
    if (not info or info['state'] in ('Z', 'X')
            or info['start_ticks'] != auth['original_parent_start_ticks']
            or info['argv'] != auth['original_parent_arguments']):
        raise RuntimeError('Original parent ended or PID identity differs; preserve without restart')
    return info


def child_age(info):
    uptime = float(Path('/proc/uptime').read_text().split()[0])
    return uptime - info['start_ticks'] / os.sysconf('SC_CLK_TCK')


def interrupt_after_worker(parent, child, result_path, deadline_seconds, check=lambda: None):
    """Linux-only handoff primitive. Parent must have Python's SIGINT handler."""
    parent_id, child_id = parent['pid'], child['pid']
    status = dict(line.split(':', 1) for line in (Path('/proc') / str(parent_id) / 'status').read_text().splitlines() if ':' in line)
    sigbit = 1 << (signal.SIGINT - 1)
    if int(status['SigIgn'].strip(), 16) & sigbit or not int(status['SigCgt'].strip(), 16) & sigbit:
        raise RuntimeError('Original parent does not handle SIGINT; boundary handoff refused')
    if process_info(parent_id)['start_ticks'] != parent['start_ticks']:
        raise RuntimeError('Parent PID changed before handoff')
    stopped = False
    try:
        os.kill(parent_id, signal.SIGSTOP); stopped = True
        limit = time.monotonic() + 5
        while process_info(parent_id)['state'] not in ('T', 't'):
            if time.monotonic() >= limit:
                raise RuntimeError('Parent suspension not confirmed')
            time.sleep(.05)
        while True:
            check()
            c = process_info(child_id)
            if c is None or c['state'] in ('Z', 'X'):
                if c is not None and c['exit_code'] != 0:
                    raise RuntimeError(f'Boundary worker failed with encoded exit={c["exit_code"]}')
                if not Path(result_path).is_file():
                    raise RuntimeError('Boundary worker ended without a complete result')
                break
            if c['start_ticks'] != child['start_ticks'] or c['ppid'] != parent_id:
                raise RuntimeError('Boundary worker identity changed')
            if child_age(c) >= deadline_seconds:
                os.kill(child_id, signal.SIGKILL)
                raise RuntimeError('Boundary worker exceeded unchanged original watchdog')
            time.sleep(.25)
        # SIGINT is pending while the parent is stopped; SIGCONT delivers it
        # before it can return to its candidate loop and launch another child.
        os.kill(parent_id, signal.SIGINT)
        os.kill(parent_id, signal.SIGCONT); stopped = False
        limit = time.monotonic() + 15
        while live(parent_id):
            if time.monotonic() >= limit:
                raise RuntimeError('Interrupted original parent did not exit; no cost writer started')
            time.sleep(.1)
        return {'parent': parent, 'worker': child, 'worker_result_path': str(result_path),
                'worker_result_sha256': sha(result_path), 'at': utc(),
                'parent_exit': process_info(parent_id), 'worker_was_not_interrupted': True,
                'original_watchdog_seconds': deadline_seconds}
    finally:
        if stopped and live(parent_id):
            os.kill(parent_id, signal.SIGCONT)


def await_boundary(auth, root, extension, guard):
    from qstreams_attn_transfer_run.plan import qualification_plan
    jobs = qualification_plan()['jobs']
    while True:
        guard.check()
        if (root / 'qualification-stop.json').exists() or list((root / 'qualification').glob('*/hard-failure.json')):
            raise RuntimeError('Original qualification hard-stopped; no automatic recovery')
        parent = parent_matches(auth)
        child_ids = (Path('/proc') / str(parent['pid']) / 'task' / str(parent['pid']) / 'children').read_text().split()
        for child_id in child_ids:
            child = process_info(int(child_id))
            if not child or not child['argv']:
                continue
            argv = child['argv']
            if '--job-index' not in argv or 'qstreams_attn_transfer_run' not in argv:
                raise RuntimeError('Unexpected original child process')
            index = int(argv[argv.index('--job-index') + 1])
            if '_candidate' in argv and index == 65:
                if not all((root/'qualification'/j['job_key']/'result.json').is_file() for j in jobs[:65]):
                    raise RuntimeError('Candidate boundary missing prior receipts')
                result = root/'qualification'/jobs[index]['job_key']/'result.json'
            elif '_full-dev' in argv:
                if not all((root/'qualification'/j['job_key']/'result.json').is_file() for j in jobs):
                    raise RuntimeError('Original cost phase began before all66 candidates')
                result = root/'qualification'/jobs[index]['job_key']/'full-dev-cost.json'
            else:
                continue
            write(extension/'handoff-start.json', {'at': utc(), 'parent': parent, 'child': child, 'expected_result': str(result)})
            def original_worker_limit():
                guard.check()
                if (datetime.now(timezone.utc) - START).total_seconds() >= 6 * 3600:
                    raise RuntimeError('Original worker reached original6h budget during boundary wait')
            receipt = interrupt_after_worker(parent, child, result, 600, original_worker_limit)
            if (root/'writer.lock').exists():
                raise RuntimeError('Original parent did not release its writer lock; no override')
            write(extension/'handoff-complete.json', receipt)
            return
        time.sleep(3)


def candidate_admission(root):
    from qstreams_attn_transfer_run.plan import qualification_plan, common_runtime
    from qstreams_attn_transfer_run.identity import validate_identity
    jobs = qualification_plan()['jobs']; rows = []; files = {}
    for j in jobs:
        folder = root/'qualification'/j['job_key']; p = folder/'result.json'
        row = read(p); identity = read(folder/'identity.json')
        validate_identity(identity)
        for k in ('family', 'mode', 'micro_batch', 'seed', 'job_key'):
            if row[k] != j[k]:
                raise RuntimeError('Candidate receipt identity mismatch')
        if (identity['source'] != SCIENCE or identity['authorization'] != OLD_AUTH
                or identity['intervention']['family'] != j['family']
                or identity['intervention']['mode'] != j['mode']
                or identity['runtime']['micro_batch'] != j['micro_batch']):
            raise RuntimeError('Candidate checkpoint identity does not match declared job')
        if (folder/'hard-failure.json').exists() or row['status'] not in ('passed', 'oom', 'finite_numerical_failure'):
            raise RuntimeError('Hard or unknown candidate result')
        if row['status'] == 'passed':
            if row.get('resume_next_update_exact') is not True or row.get('branch_opening_passed') is not True:
                raise RuntimeError('Incomplete resume/opening qualification')
            sidecar = read(folder/'checkpoint.sha256.json')
            if sidecar['sha256'] != row['checkpoint_sha256'] or sidecar['bytes'] != row['final_bytes'] or (folder/'checkpoint.pt').stat().st_size != row['final_bytes']:
                raise RuntimeError('Qualification checkpoint stat/sidecar differs')
        files[j['job_key']] = {'result_sha256': sha(p), 'identity_sha256': sha(folder/'identity.json')}
        rows.append(row)
    selected = common_runtime(rows)
    return {'at': utc(), 'micro_batch': selected, 'receipts': rows, 'files': files,
            'source': SCIENCE, 'plan': PLAN, 'production_training_authorized': False}


def validate_cost_result(value, identity_sha):
    if (value.get('tokens') != 8388608 or value.get('identity_sha256') != identity_sha
            or not isinstance(value.get('seconds'), (int, float))
            or not math.isfinite(value['seconds']) or value['seconds'] <= 0):
        raise RuntimeError('Incomplete or differently bound full-dev measurement')


def cost_worker(authorization, expected_sha, job_key, admission_sha):
    auth, root, extension, guard, binding = verified_context(authorization, expected_sha)
    if sha(extension/'candidate-admission.json') != admission_sha:
        raise RuntimeError('Candidate admission SHA changed')
    admission = read(extension/'candidate-admission.json')
    match = [r for r in admission['receipts'] if r['job_key'] == job_key and r['micro_batch'] == admission['micro_batch']]
    if len(match) != 1 or match[0]['status'] != 'passed':
        raise RuntimeError('Cost job is not a selected qualified candidate')
    row = match[0]; folder = root/'qualification'/job_key
    target = extension/'costs'/job_key/'full-dev-cost.json'
    if target.exists() or (folder/'full-dev-cost.json').exists():
        raise FileExistsError('Full-dev result already exists; no second measurement')
    if sha(folder/'result.json') != admission['files'][job_key]['result_sha256'] or sha(folder/'identity.json') != admission['files'][job_key]['identity_sha256']:
        raise RuntimeError('Candidate receipt changed since admission')
    from qstreams_attn_transfer_run.state import build_model
    from qstreams_attn_transfer_run.storage import load_checkpoint
    from qstreams_attn_transfer_run.data import dataset
    from qstreams_attn_transfer_run.diagnostics import observational
    from qstreams_v2_32.training import configure_numerics, score
    from qstreams_v2_32.audits import require_gpu
    from qstreams_v2_32.data import BatchStream
    identity = read(folder/'identity.json')
    require_gpu(); configure_numerics(1001, 'cuda')
    model = build_model(identity, 'cuda')
    # Original trusted AT1 loader validates checkpoint size and full SHA once.
    state = load_checkpoint(folder/'checkpoint.pt')
    if state['identity'] != identity:
        raise RuntimeError('Checkpoint identity changed')
    model.load_state_dict(state['model'], strict=True)
    with observational(model):
        value = score(model, BatchStream(dataset(binding, 'dev', 8388608), 0, 1, shuffle=False), ledger=guard, phase='qualification')
    result = {'seconds': value['seconds'], 'tokens': value['tokens'],
              'purpose': 'qualification timing only, not a final-trained-model result',
              'identity_sha256': identity['sha256'], 'at': utc(),
              'resource_supplement_sha256': expected_sha, 'original_source': SCIENCE}
    validate_cost_result(result, identity['sha256'])
    write(target, result)


def no_gpu_owners():
    return not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()


def controller(authorization, expected_sha):
    auth, root, extension, guard, _ = verified_context(authorization, expected_sha)
    write(extension/'controller.lock', {'pid': os.getpid(), 'at': utc()})
    try:
        await_boundary(auth, root, extension, guard)
        if live(auth['original_parent_pid']) or (root/'writer.lock').exists() or not no_gpu_owners():
            raise RuntimeError('Original writer/GPU did not fully exit')
        admission = candidate_admission(root)
        write(extension/'candidate-admission.json', admission)
        from qstreams_attn_transfer_run.storage import writer
        with writer(root, 'qualification_cost_cx1'):
            rows = admission['receipts']
            for i, row in enumerate(rows):
                if row['micro_batch'] != admission['micro_batch']:
                    continue
                guard.check()
                key = row['job_key']; old = root/'qualification'/key/'full-dev-cost.json'
                target = extension/'costs'/key/'full-dev-cost.json'
                if old.exists():
                    value = read(old)
                    identity = read(root/'qualification'/key/'identity.json')
                    validate_cost_result(value, identity['sha256'])
                    write(extension/'costs'/key/'reused.json', {'path': str(old), 'sha256': sha(old), 'at': utc()})
                else:
                    if target.exists() or (extension/'costs'/key/'launch.json').exists():
                        raise FileExistsError('Previously attempted cost job; no automatic retry')
                    if not no_gpu_owners():
                        raise RuntimeError('Unexpected GPU owner before cost job')
                    args = [sys.executable, '-B', str(Path(__file__).resolve()), '_worker',
                            '--authorization', str(authorization), '--sha', expected_sha, '--job', key,
                            '--admission-sha', sha(extension/'candidate-admission.json')]
                    directory = target.parent; directory.mkdir(parents=True, exist_ok=True)
                    with (directory/'worker.log').open('xb') as log:
                        p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
                        write(directory/'launch.json', {'pid': p.pid, 'at': utc(), 'arguments': args, 'watchdog_seconds': 2400})
                        try:
                            returncode = p.wait(timeout=min(2400, guard.remaining_seconds()))
                        except subprocess.TimeoutExpired:
                            p.kill(); p.wait()
                            write(directory/'stop.json', {'at': utc(), 'reason': 'cost_watchdog_or_total_budget', 'automatic_retry': False})
                            raise RuntimeError('Cost job watchdog stopped worker; no retry')
                    if returncode:
                        raise RuntimeError(f'Cost worker failed: {key}, exit={returncode}')
                    value = read(target)
                rows[i] = {**row, 'full_dev_seconds': value['seconds']}
            final = {**admission, 'status': 'qualification_and_measured_cost_inputs_complete',
                     'receipts': rows, 'qualification_elapsed_hours': guard.elapsed()/3600,
                     'resource_supplement_sha256': expected_sha, 'original_clock_sha256': CLOCK,
                     'at': utc(), 'production_training_authorized': False}
            write(extension/'qualification-cost-inputs.json', final)
        write(extension/'controller-complete.json', {'at': utc(), 'status': 'completed', 'cost_jobs': 33})
    except BaseException as exc:
        write(extension/'controller-stop.json', {'at': utc(), 'type': type(exc).__name__, 'error': str(exc), 'automatic_retry': False})
        raise
    finally:
        (extension/'controller.lock').unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['control', '_worker'])
    parser.add_argument('--authorization', type=Path, required=True)
    parser.add_argument('--sha', required=True)
    parser.add_argument('--job')
    parser.add_argument('--admission-sha')
    args = parser.parse_args()
    if args.action == 'control':
        controller(args.authorization, args.sha)
    else:
        if not args.job or not args.admission_sha:
            parser.error('--job and --admission-sha required for private worker')
        cost_worker(args.authorization, args.sha, args.job, args.admission_sha)


if __name__ == '__main__':
    main()
