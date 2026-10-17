"""Queue entry with persisted child causes; resource/scientific gates are unchanged."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .evidence import atomic, utc, exception_record, sha, fallback_stderr
from .runtime import install, operations_manifest, process_alive, _read_evidence


def failure_context(root, phase_command, started):
    # Diagnostics can themselves be truncated or unreadable after a process or
    # filesystem failure. Preserve the phase exception even in that case.
    try: return _failure_context(root, phase_command, started)
    except BaseException as exc:
        return {'evidence_read_errors': [exception_record(exc)]}


def _failure_context(root, phase_command, started):
    root = Path(root); recent = []; errors = []
    since = datetime.fromisoformat(started).timestamp()
    for p in (root / 'failures').glob('*.json'):
        row = _read_evidence(p)
        if row.get('status') == 'unreadable': errors.append(row); continue
        try:
            if row.get('command') == phase_command and datetime.fromisoformat(row['at']).timestamp() >= since:
                recent.append((row['at'], p, row))
        except (KeyError, ValueError): errors.append({'path': str(p), 'invalid_timestamp': True})
    result = {'evidence_read_errors': errors}
    if recent:
        _, p, row = max(recent, key=lambda r: r[0])
        result['stage_failure'] = {'path': str(p), 'sha256': sha(p), **row}
    active = root / 'active-worker.json'
    if active.exists():
        row = _read_evidence(active)
        if row.get('status') == 'unreadable':
            errors.append(row); return result
        result['last_worker'] = {**row, 'process_alive': process_alive(int(row['pid'])),
                                 'historical': datetime.fromisoformat(row['started']).timestamp() < since}
        p = root / 'jobs' / (row['job'] + '.result.json')
        if p.exists():
            result['last_worker_result'] = {'path': str(p), 'sha256': sha(p), **_read_evidence(p)}
    return result


def queue(root):
    root = Path(root).resolve()
    from qstreams_v2_32.budget import Ledger
    # No GPU launch or silent budget exception when the old clock is exhausted.
    try: Ledger(root).check()
    except BaseException as exc:
        atomic(root / 'parent-failures' / f'admission-{time.time_ns()}.json',
               {'at': utc(), 'stage': 'queue_admission', 'error': exception_record(exc), 'launched': False})
        raise
    lock = root / 'queue.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps({'pid': os.getpid(), 'phase': 'development', 'started': utc()}).encode()); os.close(fd)
    state = {'pid': os.getpid(), 'phase': 'development', 'started': utc(), 'status': 'running',
             'operations_source': operations_manifest()['sha256']}
    child = None; command = None; phase_start = state['started']
    try:
        # Retain an older queue state before updating this operational view.
        old = root / 'queue.json'
        if old.exists():
            atomic(root / 'queue-history' / f'{time.time_ns()}.json', json.loads(old.read_text(encoding='utf-8')))
        for command in (['develop'], ['package', '--development']):
            phase_start = utc()
            with (root / f"queue-development-{command[0]}-{time.time_ns()}.log").open('xb') as log:
                child = subprocess.Popen([sys.executable, '-B', '-m', 'qstreams_v2_32_logging',
                                          '--root', str(root), *command], stdout=log, stderr=subprocess.STDOUT)
                atomic(root / 'queue.json', {**state, 'stage': command[0], 'child_pid': child.pid, 'stage_started': phase_start})
                code = child.wait()
            if code:
                context = failure_context(root, command[0], phase_start)
                reason = context.get('stage_failure', {}).get('error')
                if not reason and not context.get('last_worker', {}).get('historical', True):
                    reason = context.get('last_worker_result', {}).get('error')
                raise RuntimeError(f"{command[0]} exited {code}: {reason or 'see captured child log'}")
        atomic(root / 'queue.json', {**state, 'status': 'awaiting_development_delivery', 'finished': utc()})
    except BaseException as exc:
        context = failure_context(root, command[0], phase_start) if command else {}
        row = {**state, 'status': 'incomplete', 'finished': utc(), 'error': exception_record(exc),
               'child_pid': child.pid if child else None, 'child_exit_code': child.returncode if child else None,
               'causes': context, 'automatic_retry': False}
        try:
            atomic(root / 'queue.json', row)
            atomic(root / 'queue-failures' / f'{time.time_ns()}.json', row)
        except BaseException as logging_error: fallback_stderr(logging_error, row)
        raise
    finally:
        # Keep ownership if an interrupted parent has not confirmed child exit.
        if child is None or child.poll() is not None:
            lock.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    a = p.parse_args(); install(); queue(a.root)
