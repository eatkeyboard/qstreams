import argparse,json,sys,traceback
from pathlib import Path
from .artifacts import DEFAULT_ROOT,atomic_json,read_json,utc,outside_repo

def main(argv=None):
    p=argparse.ArgumentParser(prog='qstreams-v2-32')
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('audit')
    bind=sub.add_parser('bind-data');bind.add_argument('directory',type=Path)
    data=sub.add_parser('prepare-holdout');data.add_argument('--catalog',type=Path,required=True);data.add_argument('--cache',type=Path,required=True)
    clock=sub.add_parser('start-development-clock');clock.add_argument('--start',required=True);clock.add_argument('--evidence',required=True)
    sub.add_parser('develop');sub.add_parser('quote');sub.add_parser('freeze')
    approval=sub.add_parser('approve-formal');approval.add_argument('--hours',type=float,required=True);approval.add_argument('--authorization',required=True)
    train=sub.add_parser('train');train.add_argument('--resume',action='store_true')
    recover=sub.add_parser('recover-locks');recover.add_argument('--reason',required=True)
    sub.add_parser('evaluate');sub.add_parser('report');sub.add_parser('verify-report')
    pack=sub.add_parser('package');pack.add_argument('--development',action='store_true')
    sub.add_parser('status')
    worker=sub.add_parser('_worker');worker.add_argument('job',type=Path)
    a=p.parse_args(argv);root=outside_repo(a.root)
    if a.command in ('approve-formal','freeze','train','evaluate','recover-locks'):
        from .continuation import deny_unapproved_formal
        deny_unapproved_formal(root)
    try:
        if a.command=='audit':
            from .audits import cpu_audit
            result=cpu_audit(root)
        elif a.command=='bind-data':
            from .holdout import bind_data
            result=bind_data(root,a.directory)
        elif a.command=='prepare-holdout':
            from .holdout import prepare
            from .artifacts import stage,Ledger
            from .audits import require_cpu
            require_cpu(root)
            ledger=Ledger(root) if (root/'development-ledger.json').exists() else None
            with stage(root,'prepare-holdout'):
                result=prepare(root,a.catalog,cache=a.cache,check=(lambda:ledger.check()) if ledger else lambda:None)
        elif a.command=='start-development-clock':
            from .budget import start_development
            result=start_development(root,start=a.start,evidence=a.evidence)
        elif a.command=='develop':
            from .stages import develop
            result=develop(root)
        elif a.command=='quote':
            result=read_json(root/'quote.json')
        elif a.command=='approve-formal':
            from .workflow import approve_formal
            result=approve_formal(root,a.hours,a.authorization)
        elif a.command=='freeze':
            from .workflow import freeze
            result=freeze(root)
        elif a.command=='train':
            from .stages import train_formal
            result=train_formal(root,resume=a.resume)
        elif a.command=='recover-locks':
            from .jobs import recover_locks
            result=recover_locks(root,a.reason)
        elif a.command=='evaluate':
            from .stages import evaluate_formal
            result=evaluate_formal(root)
        elif a.command=='report':
            from .report import report
            result=report(root)
        elif a.command=='verify-report':
            from .report import independent_verify
            result=independent_verify(root)
        elif a.command=='package':
            from .delivery import package
            result=package(root,development=a.development)
        elif a.command=='_worker':
            from .jobs import worker
            result=worker(a.job)
        else:
            from .artifacts import Ledger
            result={'at':utc(),'formal_training_authorized':(root/'formal-approval.json').exists()}
            for name in ('status','stage','active-worker','quote','formal-completion','evaluation-complete'):
                path=root/(name+'.json');result[name]=read_json(path) if path.exists() else {'status':'not_run'}
            for kind in ('development','formal'):
                if (root/f'{kind}-ledger.json').exists():result[kind+'_budget']=Ledger(root,kind).summary()
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2));return 0
    except BaseException as exc:
        if isinstance(exc,(KeyboardInterrupt,SystemExit)):raise
        # Preserve every distinct failure. Never overwrite an earlier scientific stop.
        import time
        atomic_json(root/'failures'/f'{a.command}-{time.time_ns()}.json',
                    {'at':utc(),'command':a.command,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(),'status':'incomplete'})
        raise
