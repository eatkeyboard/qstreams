"""Install a continuation that cannot run pilots or old impact diagnostics."""
import os
import subprocess
from . import resource
_installed = False
ALLOWED_MODES = ('validate', 'audit', 'profile', 'overhead')


class ChildProxy:
    def __getattr__(self, name): return getattr(subprocess, name)
    def Popen(self, args, **kwargs):
        args = list(args)
        if '-m' in args and args[args.index('-m')+1] in (
            'qstreams_v2_32', 'qstreams_v2_32_logging',
            *(f'qstreams_v2_32_resume_d{i}' for i in range(4, 8))):
            args[args.index('-m')+1] = 'qstreams_v2_32_resume_d8'
        return subprocess.Popen(args, **kwargs)


def require_mode(mode):
    if mode not in ALLOWED_MODES:
        raise PermissionError('D8 only continues the six remaining qualifications; no training or repeated diagnostic')


def install():
    global _installed
    if _installed: return
    if os.environ.get('QSTREAMS_V2_D8_SOURCE_SHA') != resource.manifest()['sha256']:
        raise RuntimeError('Explicit D8 source pin required')
    from qstreams_v2_32_resume_d7.entry import install as prior_install
    prior_install(); resource.install()
    from qstreams_v2_32 import jobs, stages, operations
    from qstreams_v2_32_logging import runtime as logging
    from .development import develop
    original_context = logging._context
    def context(task, job):
        row = original_context(task, job); a, _ = resource.authorization(task['root'])
        return {**row, 'd8_source': a['resume_source'], 'd8_policy': a['policy'],
                'd8_authorization_sha256': resource.sha(resource.Path(task['root'])/'authorization-d8.json')}
    original_dispatch = operations.dispatch
    def dispatch(root, args):
        resource.authorization(root); require_mode(args['mode'])
        return original_dispatch(root, args)
    logging._context = context; operations.dispatch = dispatch
    jobs.subprocess = ChildProxy(); stages.develop = develop
    _installed = True
