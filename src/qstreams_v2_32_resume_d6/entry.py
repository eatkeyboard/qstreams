"""Install explicit D6 hooks; original FP64 audit and numerical formulas remain intact."""
import os
import subprocess
from . import resource
_installed = False


class ChildProxy:
    def __getattr__(self, name): return getattr(subprocess, name)
    def Popen(self, args, **kwargs):
        args = list(args)
        if '-m' in args and args[args.index('-m')+1] in (
                'qstreams_v2_32', 'qstreams_v2_32_logging', 'qstreams_v2_32_resume_d4', 'qstreams_v2_32_resume_d5'):
            args[args.index('-m')+1] = 'qstreams_v2_32_resume_d6'
        return subprocess.Popen(args, **kwargs)


def install():
    global _installed
    if _installed: return
    if os.environ.get('QSTREAMS_V2_D6_SOURCE_SHA') != resource.manifest()['sha256']:
        raise RuntimeError('Explicit D6 source pin required')
    from qstreams_v2_32_resume_d5.entry import install as prior_install
    prior_install()
    from qstreams_v2_32 import jobs, stages, validation, operations, profiling
    from qstreams_v2_32_logging import runtime as logging
    from . import validation as amended
    from .development import develop
    from . import impact
    dispatch_impact = impact.dispatch_impact
    # D6 validation uses the already installed durable compile guard.
    amended.compilation_guard = logging.compilation_guard
    impact.compilation_guard = logging.compilation_guard
    for module in (validation, operations, profiling):
        module.execution_check = amended.execution_check
    original_context = logging._context
    def context(task, job):
        row = original_context(task, job); auth, _ = resource.authorization(task['root'])
        return {**row, 'd6_source': auth['resume_source'], 'd6_policy': auth['policy'],
                'd6_authorization_sha256': resource.sha(resource.Path(task['root'])/'authorization-d6.json')}
    original_dispatch = operations.dispatch
    def dispatch(root, args):
        resource.authorization(root)
        if args['mode'] == 'd6-impact':
            import signal
            from .policy import POLICY
            def timeout(*_): raise TimeoutError('D6 impact fixed 900-second wall cap exceeded')
            previous = signal.signal(signal.SIGALRM, timeout)
            signal.alarm(POLICY['diagnostic']['wall_cap_seconds_per_condition'])
            try: return dispatch_impact(root, args)
            finally:
                signal.alarm(0); signal.signal(signal.SIGALRM, previous)
        return original_dispatch(root, args)
    logging._context = context; operations.dispatch = dispatch
    jobs.subprocess = ChildProxy(); stages.develop = develop
    _installed = True
