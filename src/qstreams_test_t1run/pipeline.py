from pathlib import Path
from datetime import datetime, timezone
import argparse
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from qstreams_test_v1.common import ResourceGuard, digest, read, save, sha, verify_plan
from qstreams_test_v1.loader import worker_environment

def utc(): return datetime.now(timezone.utc).isoformat()

def remaining_timeout(guard, job_limit, stage_remaining):
    left = guard.check('watchdog')['remaining_hours'] * 3600
    result = min(left, job_limit, stage_remaining)
    if result <= 0:
        raise TimeoutError('T1 job/stage/total deadline reached')
    return result

def acquire(path, owner):
    save(path, owner)

def release(path, owner):
    if read(path) != owner:
        raise RuntimeError('T1 lock ownership changed')
    Path(path).unlink()

def run_job(root, name, args, guard, *, limit, stage_deadline, entry=None):
    directory = root / 'jobs' / name
    directory.mkdir(parents=True, exist_ok=False)
    env = worker_environment(entry, os.environ) if entry else dict(os.environ)
    if entry is None:
        env['CUDA_VISIBLE_DEVICES'] = ''
    timeout = remaining_timeout(guard, limit, stage_deadline-time.monotonic())
    with (directory/'output.log').open('xb') as log:
        child = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        save(directory/'start.json', {'pid':child.pid,'parent_pid':os.getpid(),'at':utc(),
                                     'timeout_seconds':timeout,'command':args,'GPU_enabled':entry is not None})
        started = time.monotonic()
        try:
            while child.poll() is None:
                guard.check(name)
                if time.monotonic()-started >= timeout:
                    raise TimeoutError('T1 job or stage watchdog reached')
                time.sleep(1)
            if child.returncode != 0:
                raise RuntimeError(f'{name} exited {child.returncode}; saved, no automatic retry')
            if time.monotonic()-started > timeout:
                raise TimeoutError('T1 job completed after deadline')
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait()
            raise
    save(directory/'complete.json', {'pid':child.pid,'at':utc(),'seconds':time.monotonic()-started})
    return child.pid

def validate_deployment(root):
    auth = read(root/'authorization.json')
    source = Path(auth['source_directory'])
    manifest = read(source/'deployment-manifest.json')
    if sha(source/'deployment-manifest.json') != auth['deployment_manifest_sha256']:
        raise RuntimeError('Deployment manifest changed')
    for name,row in manifest.items():
        path = source/name
        if not path.resolve().is_relative_to(source.resolve()) or sha(path) != row['sha256']:
            raise RuntimeError('Deployed source or input changed: '+name)
    if sha(root/'data-binding.json') != auth['data_binding_sha256']:
        raise RuntimeError('Original data binding changed')
    from qstreams_attn_transfer_run.data import validate_binding
    binding = validate_binding(root/'data-binding.json')
    plan = verify_plan(read(root/'plan.json'))
    guard = ResourceGuard(plan, auth, read(root/'clock.json'))
    guard.check('deploy-binding')
    return plan, auth, guard, binding

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--authorization-sha',required=True);args=parser.parse_args()
    root=args.root.resolve()
    if sha(root/'authorization.json') != args.authorization_sha:
        raise RuntimeError('Wrong T1 authorization')
    plan,auth,guard,binding=validate_deployment(root)
    artifact=Path(auth['artifact_directory'])
    owner={'pid':os.getpid(),'token':uuid.uuid4().hex,'scope':plan['version'],'authorization_sha256':args.authorization_sha}
    acquired=[]
    try:
        for path in (artifact/'writer.lock',root/'pipeline.lock'):
            acquire(path,owner);acquired.append(path)
        save(root/'PIPELINE_START.json',{'at':utc(),'pid':os.getpid(),'plan_sha256':plan['sha256']})
        common=[sys.executable,'-B','-m','qstreams_test_v1']
        shared=['--plan',str(root/'plan.json'),'--authorization',str(root/'authorization.json'),
                '--clock',str(root/'clock.json')]
        run_job(root,'data',common+['prepare-data',*shared,'--output',str(root/'data'),
                '--cache',auth['source_cache_directory']],guard,limit=7200,stage_deadline=time.monotonic()+7200)
        stage_deadline=time.monotonic()+7200
        (root/'qualifications').mkdir()
        for entry in plan['models']:
            run_job(root,'qualify-'+entry['run'],common+['qualify',*shared,'--run',entry['run'],
                    '--artifacts',str(artifact),'--dev-directory',binding['directory'],
                    '--output',str(root/'qualifications'/f"{entry['run']}.json")],guard,
                    limit=plan['qualification']['per_model_wall_seconds'],stage_deadline=stage_deadline,entry=entry)
        reviewer=[sys.executable,'-B','-m','qstreams_test_t1run.review','--root',str(root)]
        pid=run_job(root,'qualification-review',reviewer+['--phase','qualification'],guard,
                    limit=600,stage_deadline=time.monotonic()+600)
        reviewed=read(root/'qualification-review.json')
        if reviewed['status']!='passed' or reviewed['pid']!=pid:
            raise RuntimeError('Separate CPU qualification review required')
        # Includes all remaining8M scores, 1.25 safety, and two-hour closing reserve.
        remaining=plan['quote']['score_reference_hours']*1.25+2
        budget=guard.check('test-admission',reserve_hours=remaining)
        save(root/'RESOURCE_ADMISSION.json',{'at':utc(),**budget,'projected_remaining_hours':remaining,
                                             'covered':True,'review_sha256':sha(root/'qualification-review.json')})
        validate_deployment(root)
        (root/'scores').mkdir()
        for entry in plan['models']:
            run_job(root,'score-'+entry['run'],common+['score',*shared,'--run',entry['run'],
                    '--artifacts',str(artifact),'--test-directory',str(root/'data/test-data'),
                    '--admission',str(root/'admission.json'),
                    '--output',str(root/'scores'/f"{entry['run']}.json")],guard,
                    limit=plan['test_job_wall_seconds'],stage_deadline=time.monotonic()+plan['test_job_wall_seconds'],entry=entry)
        pid=run_job(root,'results-review',reviewer+['--phase','results'],guard,
                    limit=1800,stage_deadline=time.monotonic()+1800)
        reviewed=read(root/'results-review.json')
        if reviewed['status']!='passed' or reviewed['pid']!=pid:
            raise RuntimeError('Separate CPU results review required')
        validate_deployment(root)
        save(root/'PIPELINE_COMPLETE.json',{'at':utc(),'pid':os.getpid(),'scores':162,
             'results_review_sha256':sha(root/'results-review.json'),'delivery_complete':False,
             'pending':['unique new evidence preservation and second SHA','local report/visual review/acceptance']})
    except BaseException as exc:
        save(root/'PIPELINE_STOP.json',{'at':utc(),'pid':os.getpid(),'type':type(exc).__name__,
             'message':str(exc),'traceback':traceback.format_exc(),'automatic_retry':False,'threshold_changes':False})
        raise
    finally:
        for path in reversed(acquired): release(path,owner)

if __name__=='__main__': main()
