"""Verified D2 execution/budget binding, with explicit inherited evidence lineage."""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from .costs import effective_clock

BASE_SOURCE='9050bc3b4e4c5172e136ed8a8e80ebb77322b9a6530544ad4f0bafaba47b0300'
LEDGER_SHA='fdde86a2582b4d673c3d31f3cc11cb776df0ab225d654af842e800faff0b3bc8'
_installed=None


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def valid_auth(a):
    if (digest({k:v for k,v in a.items() if k!='sha256'})!=a.get('sha256') or
        a.get('version')!='qstreams-v2-d2' or a.get('development_cap_hours')!=36 or
        a.get('formal_authorized') is not False or a.get('base_source')!=BASE_SOURCE or
        a.get('physical_ledger_sha256')!=LEDGER_SHA or not a.get('user_authorization') or
        a.get('mhc_execution')!='original_eager' or
        a.get('physical_start')!='2026-09-21T06:26:00+00:00' or
        a.get('pause_start')!='2026-09-21T14:12:10.841942+00:00'):
        raise RuntimeError('D2 authorization changed')
    return a


def inherited_checkpoint_ok(state,condition,seed,current,checkpoints):
    recorded=state.get('identity',{});tag=state.get('_d2_inherited_checkpoint')
    if not tag or checkpoints.get(tag['path'],{}).get('sha256')!=tag['sha256']:
        return False
    from dataclasses import asdict
    workflow=recorded.get('workflow',{})
    return (recorded.get('source')==BASE_SOURCE and
            recorded.get('model')==asdict(condition.model_config()) and
            recorded.get('train',{}).get('seed')==seed==19 and
            recorded.get('train',{}).get('variant')==condition.variant and
            recorded.get('protocol')==current['protocol'] and workflow.get('source')==BASE_SOURCE and
            {**workflow,'source':current['source']}==current)


def install(manifest_path):
    global _installed
    manifest_path=Path(manifest_path).resolve()
    if _installed:
        if _installed!=str(manifest_path):raise RuntimeError('Conflicting D2 engines')
        return
    m=read(manifest_path); repo=manifest_path.parent
    if digest(m['files'])!=m['sha256']:raise RuntimeError('D2 source manifest changed')
    for n,h in m['files'].items():
        p=repo/n
        if repo not in p.resolve().parents or sha(p)!=h:raise RuntimeError('D2 source changed: '+n)
    root=Path(os.environ['QSTREAMS_V2_D2_ROOT']).resolve()
    auth_path=root/'authorization-d2.json'; auth=valid_auth(read(auth_path))
    if auth['source']!=m['sha256'] or Path(auth['source_root']).resolve()!=repo or Path(auth['artifact_root']).resolve()!=root:
        raise RuntimeError('D2 source/root scope mismatch')
    lineage=read(root/'inheritance-d2.json')
    if sha(root/'inheritance-d2.json')!=auth['inheritance_sha256'] or lineage['source']!=BASE_SOURCE:
        raise RuntimeError('Inherited evidence inventory changed')
    modules=[importlib.import_module('qstreams_v2.'+n) for n in (
        'artifacts','budget','workflow','training','jobs','audits','stages','operations',
        'profiling','runtime','full_numerical','delivery','diagnostics','backend')]
    from qstreams_v2 import artifacts, budget, workflow, jobs, audits, operations, stages
    if artifacts.source_manifest()['sha256']!=BASE_SOURCE:raise RuntimeError('Original 51 scientific files changed')
    old_source=artifacts.source_manifest; old_files=artifacts.source_files
    def source_files():
        return sorted(set(old_files())|{repo/n for n in m['files'] if n.startswith(('src/qstreams_v2_d2/','tests/qstreams_v2_d2/'))})
    artifacts.source_files=source_files
    def source_manifest():
        files={p.relative_to(repo).as_posix():artifacts.file_hash(p) for p in source_files()}
        if digest(files)!=m['sha256']:raise RuntimeError('Current D2 source differs from authorized engine')
        return {'version':'qstreams-v2.0','files':files,'sha256':m['sha256']}
    for mod in modules:
        for name,value in list(vars(mod).items()):
            if value is old_source:setattr(mod,name,source_manifest)
    old_summary=budget.Ledger.summary; old_check=budget.Ledger.check
    def summary(self):
        if self.root.resolve()!=root or self.kind!='development':
            raise PermissionError('D2 is development-only on the authorized root')
        if valid_auth(read(auth_path))!=auth or sha(self.path)!=LEDGER_SHA:
            raise RuntimeError('D2 resource or physical history changed')
        raw=old_summary(self); now=datetime.fromisoformat(raw['at'])
        stop=datetime.fromisoformat(auth['pause_start']); start=datetime.fromisoformat(auth['physical_start'])
        ap=root/'resume-anchor-d2.json'; elapsed=0.
        if ap.exists():
            anchor=read(ap)
            if sha(ap)!=os.environ.get('QSTREAMS_V2_D2_ANCHOR_SHA') or anchor['source']!=m['sha256'] or anchor['authorization']!=auth['sha256']:
                raise RuntimeError('Resume anchor identity changed; never reset')
            restart=datetime.fromisoformat(anchor['started'])
            if restart<stop or restart>now:raise RuntimeError('Invalid exclusion interval')
            elapsed=(now-restart).total_seconds()/3600
        clock=effective_clock(raw['used_hours'],(stop-start).total_seconds()/3600,elapsed)
        return {**raw,**clock,'round_used_hours':clock['used_hours'],'round_remaining_hours':clock['remaining_hours'],
                'original_allocation_hours':24,'pause_start':auth['pause_start'],'authorization_sha256':auth['sha256'],
                'formal_authorized':False,'clock_reset':False,'resume_started':ap.exists()}
    budget.Ledger.summary=summary
    def check(self,phase=None,save_margin_seconds=180):
        old_check(self,phase,save_margin_seconds)
        anchor_path=root/'resume-anchor-d2.json'
        if anchor_path.exists() and not (root/'development/execution-phase-complete-d2.json').exists():
            age=(datetime.now(timezone.utc)-datetime.fromisoformat(read(anchor_path)['started'])).total_seconds()
            if age>=6*3600-save_margin_seconds:raise budget.Deadline('D2 bounded profiling window exhausted')
    budget.Ledger.check=check
    old_cpu=audits.require_cpu
    def require_cpu(r):
        base=read(Path(r)/'audits/cpu.json')
        if base['status']!='passed' or base['source']!=BASE_SOURCE or base['counts']!={'tests':100,'failures':0,'errors':0,'skipped':0}:
            raise RuntimeError('Original CPU qualification changed')
        for name in ('local','cloud'):
            extra=read(Path(r)/f'audits/d2-cpu-{name}.json')
            if extra['status']!='passed' or extra['source']!=m['sha256'] or extra['counts']['tests']<1 or extra['counts']['failures'] or extra['counts']['errors'] or extra['counts']['skipped']:
                raise RuntimeError('D2 CPU qualification incomplete')
        return base
    audits.require_cpu=require_cpu; stages.require_cpu=require_cpu
    original_job=jobs.run_job
    def run_job(r,name,args,**kwargs):
        path=Path(r)/'jobs'/(name+'.result.json'); rel=path.relative_to(root).as_posix()
        inherited=lineage['jobs'].get(rel)
        if inherited:
            if sha(path)!=inherited['sha256']:raise RuntimeError('Inherited job receipt changed')
            old=read(path);lock=read(root/'writer.lock')
            if lock['pid']!=os.getpid() or old['source']!=BASE_SOURCE or not jobs._same_arguments(old['arguments'],args):
                raise RuntimeError('Inherited job ownership/arguments changed')
            # Only original v2 development jobs, no resuming a formal checkpoint.
            if args.get('phase','development')!='development':raise PermissionError('No formal inheritance')
            artifacts.atomic_json(root/'development/inherited-d2'/f'{name}.json',
                 {'source':BASE_SOURCE,'source_result_sha256':inherited['sha256'],'engine':m['sha256'],'arguments':args})
            if old['status']!='complete':raise jobs.JobFailure(old)
            return copy.deepcopy(old['result'])
        return original_job(r,name,args,**kwargs)
    jobs.run_job=run_job
    old_checkpoint=operations.checkpoint; old_validate=operations.validate_checkpoint_identity
    def checkpoint(r,relative):
        state=old_checkpoint(r,relative)
        row=lineage['checkpoints'].get(relative)
        if row:
            if read((Path(r)/relative).with_suffix('.sha256.json'))['sha256']!=row['sha256']:
                raise RuntimeError('Inherited checkpoint digest changed')
            state['_d2_inherited_checkpoint']={'path':relative,'sha256':row['sha256']}
        return state
    def validate(r,state,condition,seed):
        if state.get('identity',{}).get('source')==BASE_SOURCE:
            if not inherited_checkpoint_ok(state,condition,seed,workflow.identity(r),lineage['checkpoints']):
                raise RuntimeError('Unauthorized inherited checkpoint')
            return
        return old_validate(r,state,condition,seed)
    operations.checkpoint=checkpoint;operations.validate_checkpoint_identity=validate
    # None of the bounded compiler probes qualified. Every numerical/model path
    # stays exactly as in the original 51 files; MHC reuses its qualified eager.
    from qstreams_v2 import cli
    original_main=cli.main
    def main(argv=None):
        import sys
        guard_commands(sys.argv[1:] if argv is None else argv)
        return original_main(argv)
    cli.main=main
    def deny_formal(*args,**kwargs):raise PermissionError('Formal experiment not authorized')
    workflow.approve_formal=deny_formal;workflow.freeze=deny_formal
    stages.train_formal=deny_formal;stages.evaluate_formal=deny_formal
    from . import development
    development.run_job=run_job
    stages.develop=development.develop
    _installed=str(manifest_path)


def guard_commands(argv):
    forbidden={'approve-formal','freeze','train','evaluate','recover-locks','start-development-clock','bind-data','prepare-holdout'}
    if forbidden.intersection(argv) or ('--phase' in argv and argv[argv.index('--phase')+1]!='development'):
        raise PermissionError('D2 user authorized repair/development, not formal training')
