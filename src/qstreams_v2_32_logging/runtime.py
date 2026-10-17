"""Attach durable failure evidence across worker, parent and process exit boundaries."""
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .evidence import CURRENT, Journal, atomic, utc, exception_record, fallback_stderr, reference, sha

BASE_SOURCE = '8292efbd42198e283a29fe62daa82acc8af4976278abd852f9952357d79aff02'
_installed = False
_original_worker = None
_original_run_job = None
_original_guard = None


@contextmanager
def compilation_guard(enabled):
    from qstreams_v2_32.compile_guard import _depth
    journal = CURRENT.get()
    measured = bool(enabled and journal is not None and not _depth.get())
    started = time.monotonic()
    if measured: journal.record('compile_call_start', first_call_limit_seconds=600)
    try:
        with _original_guard(enabled): yield
    except BaseException as exc:
        if measured:
            try: journal.record('compile_call_failed', seconds=time.monotonic()-started, exception=exception_record(exc))
            except BaseException as logging_error: fallback_stderr(logging_error, exception_record(exc))
        raise
    else:
        if measured: journal.record('compile_call_end', seconds=time.monotonic()-started)


def operations_manifest():
    root = Path(__file__).resolve().parent
    files = {p.name: sha(p) for p in sorted(root.glob('*.py'))}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'files': files, 'sha256': digest, 'base_source': BASE_SOURCE}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _read_evidence(path):
    try:
        row = _read(path)
        if not isinstance(row, dict): raise ValueError('Evidence must be a JSON object')
        return row
    except (OSError, ValueError) as exc:
        return {'status': 'unreadable', 'evidence_read_error': repr(exc), 'path': str(path)}


def _context(task, job):
    root = Path(task['root']).resolve(); args = task['arguments']
    checkpoint = args.get('checkpoint'); checksum = None
    if checkpoint:
        p = (root / checkpoint).resolve()
        if root not in p.parents: raise RuntimeError('Checkpoint metadata path escapes artifact root')
        sidecar = p.with_suffix('.sha256.json')
        if sidecar.is_file(): checksum = _read(sidecar)['sha256']
    return {'job': str(Path(job).resolve()), 'root': str(root), 'science_source': task['source'],
            'operations_source': operations_manifest()['sha256'], 'arguments': args,
            'checkpoint_sha256': checksum, 'parent_pid': task['parent_pid'], 'pid': os.getpid()}


def _attach_failure(output, task, exc, journal):
    try:
        row = _read(output) if Path(output).exists() else {
            'status': 'failed', 'source': task['source'], 'arguments': task['arguments'],
            'kind': 'hard_failure', 'error': f'{type(exc).__name__}: {exc}', 'at': utc()}
        if row.get('status') == 'complete':
            # A failed evidence commit must not leave a reusable success receipt.
            row.update(status='failed', kind='evidence_io',
                       error=f'{type(exc).__name__}: {exc}', at=utc())
        row.update(exception=exception_record(exc), diagnostics=reference(journal),
                   operations_source=operations_manifest()['sha256'])
        atomic(output, row)
        return row
    except BaseException as logging_error:
        fallback_stderr(logging_error, exception_record(exc))
        return None


def worker(job):
    task = _read(job); root = Path(task['root']); output = Path(task['output'])
    if output.exists():
        raise RuntimeError('Existing worker receipt is immutable; no silent retry')
    journal = None; token = None
    try:
        # Identity errors in the original worker occur before its dispatch try:
        # this outer boundary records those errors too, without swallowing them.
        context = _context(task, job)
        journal = Journal(root / 'diagnostics' / (Path(job).stem + f'-{time.time_ns()}'), context)
        token = CURRENT.set(journal)
        result = _original_worker(job)
        journal.finish('complete')
        receipt = _read(output)
        receipt.update(diagnostics=reference(journal), operations_source=operations_manifest()['sha256'])
        atomic(output, receipt)
        return result
    except BaseException as exc:
        if journal is not None: journal.failed(exc)
        _attach_failure(output, task, exc, journal)
        raise
    finally:
        if token is not None: CURRENT.reset(token)


def _tail(path, limit=8192):
    try:
        with Path(path).open('rb') as f:
            f.seek(0, 2); f.seek(max(0, f.tell()-limit)); return f.read().decode('utf-8', errors='replace')
    except OSError:
        return None


def _latest_diagnostics(root, name):
    parent = Path(root) / 'diagnostics'
    folders = sorted((p for p in parent.glob(name + '-*') if p.is_dir()), reverse=True)
    if not folders: return None
    p = folders[0] / 'state.json'
    if not p.exists(): return None
    row = _read_evidence(p)
    return {'path': str(p), 'sha256': sha(p), 'last_stage': row.get('last_stage'),
            'status': row['status'], 'context': row.get('context'),
            'evidence_read_error': row.get('evidence_read_error')}


def process_alive(pid):
    if pid <= 0: return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            # Access denied or another query failure is not proof of exit.
            return False if ctypes.get_last_error() == 87 else None
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)): return None
            return code.value == 259
        finally: kernel.CloseHandle(handle)
    try: os.kill(pid, 0)
    except ProcessLookupError: return False
    except PermissionError: return None
    return True


def terminal_worker_state(root, name, row):
    p = Path(root) / 'active-worker.json'
    if not p.exists(): return
    active = _read(p)
    if active.get('job') != name: return
    alive = process_alive(int(active['pid']))
    # Never erase an unconfirmed live owner, including after an interrupted parent.
    if alive is not False: return
    atomic(p, {**active, 'status': row.get('status', 'incomplete'), 'running': False, 'finished': utc(),
               'result': str(Path(root) / 'jobs' / (name + '.result.json')),
               'kind': row.get('kind'), 'error': row.get('error'), 'diagnostics': row.get('diagnostics')})


def run_job(root, name, arguments, *, timeout=None):
    root = Path(root); output = root / 'jobs' / (name + '.result.json')
    existed = output.exists()
    try:
        return _original_run_job(root, name, arguments, timeout=timeout)
    except BaseException as exc:
        # Preserve old failures immutably: a new parent-side observation references
        # them instead of rewriting or retrying them.
        row = _read_evidence(output) if output.exists() else {'status': 'failed', 'kind': 'dispatch', 'error': str(exc)}
        observation = {'at': utc(), 'job': name, 'worker_result': str(output),
                       'original_receipt_existed': existed, 'kind': row.get('kind'),
                       'error': row.get('error') or str(exc), 'exception': exception_record(exc),
                       'evidence_read_error': row.get('evidence_read_error')}
        try:
            observation.update(worker_result_sha256=sha(output) if output.exists() else None,
                diagnostics=row.get('diagnostics') or _latest_diagnostics(root, name),
                log_tail=_tail(root / 'jobs' / (name + '.log')),
                compile_guard=_read_evidence(root / 'jobs' / (name + '.compile.json'))
                              if (root / 'jobs' / (name + '.compile.json')).exists() else None)
        except BaseException as logging_error:
            observation['evidence_collection_error'] = exception_record(logging_error)
        path = root / 'parent-failures' / f'{name}-{time.time_ns()}.json'
        try: atomic(path, observation)
        except BaseException as logging_error: fallback_stderr(logging_error, observation)
        if hasattr(exc, 'receipt'):
            exc.receipt = {**exc.receipt, 'parent_evidence': str(path)}
            exc.args = (f"{observation['kind']}: {observation['error']}; evidence={path}",)
        raise
    finally:
        if output.exists():
            try: terminal_worker_state(root, name, _read(output))
            except BaseException as logging_error:
                fallback_stderr(logging_error, {'job': name, 'terminal_state_update': 'failed'})


class SubprocessProxy:
    """Only jobs.py uses this proxy; the shared subprocess module is not mutated."""
    def __getattr__(self, name): return getattr(subprocess, name)

    def Popen(self, args, **kwargs):
        args = list(args)
        if '-m' in args and args[args.index('-m')+1] == 'qstreams_v2_32':
            args[args.index('-m')+1] = 'qstreams_v2_32_logging'
        return subprocess.Popen(args, **kwargs)


def install():
    global _installed, _original_worker, _original_run_job, _original_guard
    if _installed: return
    from qstreams_v2_32 import artifacts, jobs, validation, operations, profiling, development, stages
    from . import validation as observed
    if artifacts.source_manifest()['sha256'] != BASE_SOURCE:
        raise RuntimeError('Frozen D3 source changed; logging overlay cannot be installed')
    expected = os.environ.get('QSTREAMS_V2_LOGGING_SHA')
    if expected != operations_manifest()['sha256']:
        raise RuntimeError('Explicit logging-overlay source identity required')
    _original_worker = jobs.worker; _original_run_job = jobs.run_job
    guard_module = importlib.import_module('qstreams_v2_32.compile_guard')
    _original_guard = guard_module.compilation_guard
    modules = [importlib.import_module('qstreams_v2_32.' + name) for name in
               ('compile_guard', 'training', 'profiling', 'backend', 'numerical_helpers', 'validation', 'operations')]
    for module in [*modules, observed]:
        if getattr(module, 'compilation_guard', None) is _original_guard:
            module.compilation_guard = compilation_guard
    old_check = validation.execution_check
    for module in (validation, operations, profiling):
        if getattr(module, 'execution_check', None) is old_check:
            module.execution_check = observed.execution_check
    for module in (jobs, development, stages):
        if getattr(module, 'run_job', None) is _original_run_job: module.run_job = run_job
    jobs.worker = worker
    jobs.subprocess = SubprocessProxy()
    _installed = True
