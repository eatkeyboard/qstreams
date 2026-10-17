"""Install D7 operational hooks without changing any frozen scientific file."""
import os
import subprocess
import time
import signal
import json
from pathlib import Path
from . import resource
_installed=False


class DeadlineProcess:
    """Parent-side deadline includes worker imports and a blocked CUDA call."""
    def __init__(self,process,task,seconds):
        self.process=process;self.task=task;self.deadline=time.monotonic()+seconds
    def __getattr__(self,name):return getattr(self.process,name)
    def poll(self):
        code=self.process.poll()
        if code is None and time.monotonic()>=self.deadline:
            if os.name=='nt':self.process.kill()
            else:os.killpg(self.process.pid,signal.SIGKILL)
            self.process.wait()
            from qstreams_v2_32_logging.evidence import atomic,utc
            output=Path(self.task['output'])
            if not output.exists():
                atomic(output,{'status':'failed','source':self.task['source'],'arguments':self.task['arguments'],
                    'kind':'diagnostic_timeout','error':'D7 one-hour parent wall deadline; worker group terminated without retry','at':utc()})
            return self.process.returncode
        return code


class ChildProxy:
    def __getattr__(self,name):return getattr(subprocess,name)
    def Popen(self,args,**kwargs):
        args=list(args)
        if '-m' in args and args[args.index('-m')+1] in (
            'qstreams_v2_32','qstreams_v2_32_logging','qstreams_v2_32_resume_d4',
            'qstreams_v2_32_resume_d5','qstreams_v2_32_resume_d6'):
            args[args.index('-m')+1]='qstreams_v2_32_resume_d7'
        task=None
        if '_worker' in args and Path(args[-1]).is_file():
            candidate=json.loads(Path(args[-1]).read_text())
            if candidate['arguments']['mode']=='d7-impact':task=candidate
        process=subprocess.Popen(args,**kwargs)
        if task:
            from .policy import POLICY
            return DeadlineProcess(process,task,POLICY['diagnostic']['wall_cap_seconds'])
        return process


def install():
    global _installed
    if _installed:return
    if os.environ.get('QSTREAMS_V2_D7_SOURCE_SHA')!=resource.manifest()['sha256']:
        raise RuntimeError('Explicit D7 source pin required')
    from qstreams_v2_32_resume_d6.entry import install as prior_install
    prior_install()
    from qstreams_v2_32 import jobs,stages,operations
    from qstreams_v2_32_logging import runtime as logging
    from . import observation,impact
    from .development import develop
    observation.compilation_guard=logging.compilation_guard
    original_context=logging._context
    def context(task,job):
        row=original_context(task,job);a,_=resource.authorization(task['root'])
        return {**row,'d7_source':a['resume_source'],'d7_policy':a['policy'],
                'd7_authorization_sha256':resource.sha(resource.Path(task['root'])/'authorization-d7.json')}
    original_dispatch=operations.dispatch
    def dispatch(root,args):
        resource.authorization(root)
        if args['mode']=='d7-impact':
            import signal
            from .policy import POLICY
            def timeout(*_):raise impact.DiagnosticTimeout('D7 diagnostic fixed one-hour wall cap exceeded')
            previous=signal.signal(signal.SIGALRM,timeout);signal.alarm(POLICY['diagnostic']['wall_cap_seconds'])
            try:return impact.dispatch_impact(root,args)
            except impact.DiagnosticTimeout as exc:
                from qstreams_v2_32_logging.evidence import record,exception_record
                from qstreams_v2_32.artifacts import atomic_json
                row={'status':'incomplete','reason':'diagnostic_timeout','exception':exception_record(exc),
                     'measurement_retried':False,'harm_conclusion':'undetermined'}
                record('d7_bounded_diagnostic_incomplete',**row);atomic_json(root/args['receipt'],row)
                return row
            finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous)
        return original_dispatch(root,args)
    logging._context=context;operations.dispatch=dispatch
    jobs.subprocess=ChildProxy();stages.develop=develop;_installed=True
