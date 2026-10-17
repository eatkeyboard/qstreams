"""Single continuation supervisor; complete development, then wait for depth delivery."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from qstreams_v2_32_logging.evidence import atomic, utc, exception_record, fallback_stderr
from qstreams_v2_32_logging.queue import failure_context
from .entry import install
from .resource import authorization, manifest


def queue(root):
    from qstreams_v2_32.budget import Ledger
    root = Path(root).resolve(); authorization(root); Ledger(root).check()
    lock = root/'queue.lock'
    fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd, json.dumps({'pid': os.getpid(), 'phase': 'development-d8', 'started': utc()}).encode())
    os.close(fd)
    state = {'pid': os.getpid(), 'phase': 'development-d8', 'started': utc(),
             'status': 'running', 'operations_source': manifest()['sha256']}
    child = None
    try:
        if (root/'queue.json').exists():
            atomic(root/'queue-history'/f'{time.time_ns()}.json', json.loads((root/'queue.json').read_text()))
        with (root/'queue-development-d8.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-B', '-m', 'qstreams_v2_32_resume_d8',
                '--root', str(root), 'develop'], stdout=log, stderr=subprocess.STDOUT)
            atomic(root/'queue.json', {**state, 'child_pid': child.pid, 'stage': 'develop'})
            code = child.wait()
        if code: raise RuntimeError(f'D8 development exited {code}; see saved child causes')
        atomic(root/'queue.json', {**state, 'status': 'awaiting_depth_diagnostics_and_delivery',
                                 'finished': utc(), 'formal_authorized': False})
    except BaseException as exc:
        row = {**state, 'status': 'incomplete', 'finished': utc(), 'error': exception_record(exc),
            'child_pid': child.pid if child else None, 'child_exit_code': child.returncode if child else None,
            'causes': failure_context(root, 'develop', state['started']), 'automatic_retry': False}
        try:
            atomic(root/'queue.json', row); atomic(root/'queue-failures'/f'd8-{time.time_ns()}.json', row)
        except BaseException as error: fallback_stderr(error, row)
        raise
    finally:
        if child is None or child.poll() is not None: lock.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    args = p.parse_args(); install(); queue(args.root)
