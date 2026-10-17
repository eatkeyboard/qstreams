"""One parent, one bounded worker; failures never silently retry."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from .artifacts import atomic_json,read_json,source_manifest,utc
from .config import digest

class JobFailure(RuntimeError):
    def __init__(self,receipt):self.receipt=receipt;super().__init__(receipt.get('error','Worker failed'))

def _same_arguments(a,b):
    return {k:v for k,v in a.items() if k!='resume'}=={k:v for k,v in b.items() if k!='resume'}

def recover_locks(root,reason):
    """Explicit infrastructure recovery, never a numerical/scientific retry."""
    if not reason.strip():raise ValueError('Infrastructure evidence/reason required')
    from .workflow import require_frozen
    f=require_frozen(root);pids=set()
    for name in ('queue.lock','writer.lock','active-worker.json'):
        p=root/name
        if p.exists():pids.add(int(read_json(p)['pid']))
    for pid in pids:
        if pid<=0:raise RuntimeError('Invalid owner PID')
        try:os.kill(pid,0)
        except ProcessLookupError:pass
        else:raise RuntimeError(f'Prior owner PID {pid} is still present; no duplicate recovery')
    evidence={'at':utc(),'reason':reason,'confirmed_absent_pids':sorted(pids),'freeze_sha256':f['sha256']}
    atomic_json(root/'infrastructure-recovery.json',evidence)
    for name in ('queue.lock','writer.lock'):
        p=root/name
        if p.exists():p.replace(root/f'preserved-{time.time_ns()}-{name}.json')
    return evidence

def run_job(root,name,arguments,*,timeout=None):
    directory=root/'jobs';directory.mkdir(parents=True,exist_ok=True)
    job=directory/(name+'.json');output=directory/(name+'.result.json')
    lock=read_json(root/'writer.lock')
    if lock['pid']!=os.getpid(): raise RuntimeError('Only the unique lock owner may dispatch work')
    task={'root':str(root.resolve()),'source':source_manifest()['sha256'],'parent_pid':os.getpid(),
          'lock_started':lock['started'],'arguments':arguments,'output':str(output.resolve())}
    if output.exists():
        old=read_json(output)
        if old.get('source')!=task['source'] or not _same_arguments(old.get('arguments',{}),arguments):raise RuntimeError('Prior job identity differs')
        if old['status']=='complete':return old['result']
        if not (arguments.get('resume') and old.get('kind') in ('worker_exit','infrastructure')):raise JobFailure(old)
    if job.exists():
        if not (arguments.get('resume') and arguments.get('mode')=='train' and arguments.get('phase')=='formal'):
            raise RuntimeError('Incomplete job retained; explicit infrastructure recovery is required')
        recovery=read_json(root/'infrastructure-recovery.json')
        previous=read_json(job)
        if previous['source']!=task['source'] or not _same_arguments(previous['arguments'],arguments):raise RuntimeError('Recovery changes original run')
        status=read_json(root/arguments['run_directory']/'status.json')
        if status.get('hard_failure') or status.get('nonfinite_events'):raise RuntimeError('Scientific failure cannot be retried')
        return run_job(root,f'{name}-recovery-{time.time_ns()}',arguments,timeout=timeout)
    atomic_json(job,task)
    wall_start=time.perf_counter()
    guard=directory/(name+'.compile.json');env={**os.environ,'QSTREAMS_V2_32_COMPILE_GUARD':str(guard.resolve())}
    from .budget import Ledger
    remaining=Ledger(root,'formal' if arguments.get('phase')=='formal' else 'development').summary()['remaining_hours']
    deadline=time.time()+remaining*3600-30
    with (directory/(name+'.log')).open('xb') as log:
        process=subprocess.Popen([sys.executable,'-B','-m','qstreams_v2_32','--root',str(root),'_worker',str(job)],stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=os.name!='nt',env=env)
        atomic_json(root/'active-worker.json',{'pid':process.pid,'job':name,'started':utc(),'arguments':arguments})
        try:
            while process.poll() is None:
                if time.time()>=deadline:
                    if os.name=='nt':process.kill()
                    else:os.killpg(process.pid,signal.SIGKILL)
                    process.wait()
                    value={'status':'failed','source':task['source'],'arguments':arguments,'kind':'budget_deadline',
                           'error':'Hard paid-time ceiling; preserve published recovery points and stop','at':utc()}
                    atomic_json(output,value);raise JobFailure(value)
                if guard.exists():
                    current=read_json(guard)
                    if current.get('active') and time.time()-current['start']>600:
                        raise subprocess.TimeoutExpired(process.args,600)
                time.sleep(.5)
            code=process.returncode
        except subprocess.TimeoutExpired:
            if os.name=='nt':process.kill()
            else:os.killpg(process.pid,signal.SIGKILL)
            process.wait()
            value={'status':'failed','source':task['source'],'arguments':arguments,'kind':'compile_timeout',
                   'error':'One first-call compilation exceeded 600 seconds; worker process group terminated','at':utc()}
            atomic_json(output,value);raise JobFailure(value)
    if not output.exists():
        value={'status':'failed','source':task['source'],'arguments':arguments,'kind':'worker_exit',
               'error':f'Worker exited {code} without complete receipt','at':utc()}
        atomic_json(output,value);raise JobFailure(value)
    result=read_json(output)
    if code or result['status']!='complete':raise JobFailure(result)
    result['worker_wall_seconds']=time.perf_counter()-wall_start
    result['result']['job_wall_seconds']=result['worker_wall_seconds']
    atomic_json(output,result)
    return result['result']

def worker(job):
    value=read_json(job);root=Path(value['root']);args=value['arguments'];lock=read_json(root/'writer.lock')
    if (os.getppid()!=value['parent_pid'] or lock['pid']!=value['parent_pid'] or
        lock['started']!=value['lock_started'] or source_manifest()['sha256']!=value['source']):
        raise RuntimeError('Worker parent or source identity changed')
    from .operations import dispatch
    from .validation import CandidateRejected
    import torch
    try:result=dispatch(root,args)
    except BaseException as exc:
        name=type(exc).__name__
        kind=('oom' if isinstance(exc,torch.cuda.OutOfMemoryError) else 'correctness' if isinstance(exc,CandidateRejected)
              else 'nonfinite' if isinstance(exc,FloatingPointError) else 'infrastructure' if isinstance(exc,(KeyboardInterrupt,ConnectionError)) else 'compiler' if name in
              ('BackendCompilerFailed','InductorError','Unsupported','RecompileError') else 'hard_failure')
        atomic_json(Path(value['output']),{'status':'failed','source':value['source'],'arguments':args,
                    'kind':kind,'error':f'{name}: {exc}','at':utc()})
        raise
    atomic_json(Path(value['output']),{'status':'complete','source':value['source'],'arguments':args,'result':result,'at':utc()})
    return result
