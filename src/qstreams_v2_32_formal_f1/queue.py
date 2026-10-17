"""One authorized formal supervisor. Hard stops retain the complete exception chain."""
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
from .resource import require_frozen, manifest


def queue(root):
    root = Path(root).resolve(); f = require_frozen(root)
    lock = root/'queue.lock'
    with lock.open('x') as out: json.dump({'pid':os.getpid(),'phase':'formal-f1','started':utc()},out)
    state = {'pid':os.getpid(),'phase':'formal-f1','started':utc(),'status':'running',
             'operations_source':manifest()['sha256'],'freeze':f['sha256'],'formal_authorized':True}
    child = None; phase = 'train'
    try:
        if (root/'queue.json').exists(): atomic(root/'queue-history'/f'{time.time_ns()}.json',json.loads((root/'queue.json').read_text()))
        for phase in ('train','evaluate','report','verify-report','package'):
            if phase!='train':
                from qstreams_v2_32.budget import Ledger
                Ledger(root,'formal').check('evaluate')
            with (root/f'queue-formal-f1-{phase}.log').open('xb') as log:
                child = subprocess.Popen([sys.executable,'-B','-m','qstreams_v2_32_formal_f1',
                    '--root',str(root),phase],stdout=log,stderr=subprocess.STDOUT)
                atomic(root/'queue.json',{**state,'child_pid':child.pid,'stage':phase})
                code = child.wait()
            if code: raise RuntimeError(f'Formal {phase} exited {code}; saved child evidence is authoritative')
            if phase!='train': Ledger(root,'formal').check('evaluate')
        atomic(root/'queue.json',{**state,'status':'awaiting_backup_and_visual_acceptance','finished':utc(),
            'pending':['unique final checkpoint transfer + independent SHA','independent evidence/depth review','all figures and HTML visual review','final acceptance']})
    except BaseException as exc:
        row = {**state,'status':'incomplete','stage':phase,'finished':utc(),'error':exception_record(exc),
            'child_pid':child.pid if child else None,'child_exit_code':child.returncode if child else None,
            'causes':failure_context(root,phase,state['started']),'automatic_retry':False}
        try: atomic(root/'queue.json',row); atomic(root/'queue-failures'/f'formal-f1-{time.time_ns()}.json',row)
        except BaseException as error: fallback_stderr(error,row)
        raise
    finally:
        if child is None or child.poll() is not None: lock.unlink(missing_ok=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();install();queue(a.root)
