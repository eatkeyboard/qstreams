import argparse
import json
import time
from pathlib import Path
from .entry import install


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    p.add_argument('command',choices=('freeze','train','evaluate','report','verify-report','package','_worker','status'))
    p.add_argument('job',nargs='?',type=Path); p.add_argument('--resume',action='store_true')
    a = p.parse_args(); install(); root = a.root.resolve()
    from . import resource
    from qstreams_v2_32.artifacts import atomic_json, read_json, utc
    try:
        if a.command == 'freeze': value = resource.approve_and_freeze(root)
        elif a.command == 'train':
            from .stages import train_formal
            value = train_formal(root,resume=a.resume)
        elif a.command == 'evaluate':
            from qstreams_v2_32.stages import evaluate_formal
            value = evaluate_formal(root)
        elif a.command in ('report','verify-report'):
            from qstreams_v2_32.report import report, independent_verify
            value = (report if a.command=='report' else independent_verify)(root)
        elif a.command == 'package':
            from .delivery import package
            value = package(root)
        elif a.command == '_worker':
            from qstreams_v2_32.jobs import worker
            if a.job is None: raise ValueError('Worker job required')
            value = worker(a.job)
        else:
            from qstreams_v2_32.budget import Ledger
            value = {'at':utc(), 'freeze':resource.require_frozen(root)['sha256'], 'budget':Ledger(root,'formal').summary()}
        print(json.dumps(value,ensure_ascii=True,allow_nan=False)); return 0
    except BaseException as exc:
        from qstreams_v2_32_logging.evidence import exception_record
        atomic_json(root/'failures'/f'formal-f1-{a.command}-{time.time_ns()}.json',
                    {'at':utc(),'command':a.command,'error':exception_record(exc),'automatic_retry':False})
        raise

if __name__ == '__main__': main()
