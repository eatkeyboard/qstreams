"""Install only logging, accepted execution checks, and the explicit F1 resource entry."""
import os
import subprocess
from pathlib import Path
from . import resource
from .policy import POLICY
_installed = False


class ChildProxy:
    def __getattr__(self, name): return getattr(subprocess, name)
    def Popen(self, args, **kwargs):
        args = list(args)
        if '-m' in args and args[args.index('-m')+1] in ('qstreams_v2_32', 'qstreams_v2_32_logging'):
            args[args.index('-m')+1] = 'qstreams_v2_32_formal_f1'
        return subprocess.Popen(args, **kwargs)


def verify_packages():
    from qstreams_v2_32.artifacts import read_json, file_hash, source_manifest
    if source_manifest()['sha256'] != POLICY['science']:
        raise RuntimeError('Frozen scientific55 source changed')
    base = Path(__file__).resolve().parents[2]
    m = read_json(base/'SOURCE_MANIFEST.json')
    if m['resume_source'] != resource.manifest()['sha256'] or os.environ.get('QSTREAMS_FORMAL_F1_SOURCE_SHA') != m['resume_source']:
        raise RuntimeError('Explicit F1 source pin required')
    for folder, expected in {**m['dependency_packages'], str(base): m['sha256']}.items():
        folder = Path(folder); other = read_json(folder/'SOURCE_MANIFEST.json')
        if other['sha256'] != expected: raise RuntimeError('Dependency package identity changed')
        for name, sha in other['files'].items():
            if file_hash(folder/name) != sha: raise RuntimeError('Dependency member changed: '+name)


def install():
    global _installed
    if _installed: return
    verify_packages()
    from qstreams_v2_32_logging import runtime as logging
    logging.install()
    from qstreams_v2_32_resume_d6 import validation as amended
    from qstreams_v2_32 import jobs, workflow, stages, operations, validation, profiling, continuation
    from qstreams_v2_32.budget import Ledger
    from . import stages as formal_stages
    from .operations import dispatch
    amended.compilation_guard = logging.compilation_guard
    for module in (operations, validation, profiling): module.execution_check = amended.execution_check
    for module in (workflow, stages):
        module.require_frozen = resource.require_frozen
        module.start_formal = resource.start_formal
    continuation.deny_unapproved_formal = resource.authorization
    Ledger.closing_hours = resource.formal_closing_hours
    original_summary = Ledger.summary
    def summary(ledger):
        if ledger.kind == 'formal': resource.verify_clock(ledger.root, resource.read_json(ledger.path))
        return original_summary(ledger)
    Ledger.summary = summary
    operations.dispatch = dispatch
    jobs.subprocess = ChildProxy()
    stages.train_formal = formal_stages.train_formal
    stages.preflight = formal_stages.preflight
    old_context = logging._context
    def context(task, job):
        row = old_context(task, job); f = resource.require_frozen(Path(task['root']))
        return {**row, 'formal_f1_source': resource.manifest()['sha256'], 'freeze_sha256': f['sha256'],
                'depth_source': POLICY['depth_source'], 'formal_cap_hours': 200}
    logging._context = context
    _installed = True
