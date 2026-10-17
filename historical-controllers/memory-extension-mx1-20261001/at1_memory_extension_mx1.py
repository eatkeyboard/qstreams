"""MX1: approved28/30GiB policy, one formerly capped candidate, then selected costs."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,math,os,subprocess,sys,time
import at1_cost_extension as cx
from memory_policy_mx1 import ALLOCATED,RESERVED,NUMERIC,limits,candidate_function

CX1_AUTH='d4ce85523b2e6fdef9dbdb1a7fbfe55f6a2722e03cbedfd6457d931b51963005'
TARGET='GR-o_ffn_lora-m32'
read,sha,write,utc=cx.read,cx.sha,cx.write,cx.utc

def validate_authority(a):
    exact={'schema':'at1-memory-extension-mx1','approved':True,'original_source':cx.SCIENCE,
        'original_plan':cx.PLAN,'original_clock_sha256':cx.CLOCK,'data_binding_sha256':cx.DATA,
        'cx1_authorization_sha256':CX1_AUTH,'allocated_bytes':ALLOCATED,'reserved_bytes':RESERVED,
        'total_cap_hours':15,'candidate_watchdog_seconds':600,'full_dev_watchdog_seconds':2400,
        'permitted_new_candidate':TARGET,'candidate_attempts':1,'uniform_policy_all_33':True,
        'numerical_limits_unchanged':True,'original_failure_preserved':True,
        'clock_reset':False,'idle_exclusions':False,'F1_hours_transferred':0,
        'production_training_authorized':False,'automatic_retry':False}
    if any(a.get(k)!=v for k,v in exact.items()) or not a.get('human_authorization'):
        raise RuntimeError('MX1 authorization does not match approved scope')

def verified(path,expected):
    if sha(path)!=expected:raise RuntimeError('MX1 authorization SHA differs')
    a=read(path);validate_authority(a)
    old,root,cost,clock,binding=cx.verified_context(Path(a['cx1_authorization_path']),CX1_AUTH)
    source=Path(a['extension_source']);out=Path(a['extension_artifacts'])
    if sha(source/'source-manifest.json')!=a['extension_manifest_sha256']:raise RuntimeError('MX1 manifest differs')
    for n,h in read(source/'source-manifest.json')['files'].items():
        if sha(source/n)!=h:raise RuntimeError('MX1 source differs: '+n)
    for n,h in a['fixed_inputs'].items():
        if sha(root/n)!=h:raise RuntimeError('Fixed source/result differs: '+n)
    if read(root/'qualification'/TARGET/'result.json')['status']!='oom':raise RuntimeError('Original failed candidate was overwritten')
    return a,root,cost,out,clock,binding

def parent_matches(a):
    p=cx.process_info(a['previous_parent']['pid']);old=a['previous_parent']
    if not p or p['state'] in ('Z','X') or p['start_ticks']!=old['start_ticks'] or p['argv']!=old['argv']:
        raise RuntimeError('Prior cost parent identity changed')
    return p

def handoff(a,root,cost,out,clock):
    parent=parent_matches(a)
    if read(root/'writer.lock')['pid']!=parent['pid'] or (cost/'controller-stop.json').exists():
        raise RuntimeError('Prior cost writer stopped or changed')
    deadline=time.monotonic()+10
    while True:
        children=(Path('/proc')/str(parent['pid'])/'task'/str(parent['pid'])/'children').read_text().split()
        if len(children)==1:
            child=cx.process_info(int(children[0]));args=child['argv']
            if args and '_worker' in args and '--job' in args and 'at1_cost_extension.py' in args[2]:break
        if time.monotonic()>=deadline:raise RuntimeError('No identifiable cost worker at boundary')
        clock.check();time.sleep(.1)
    job=args[args.index('--job')+1];result=cost/'costs'/job/'full-dev-cost.json'
    write(out/'handoff-start.json',{'at':utc(),'parent':parent,'child':child,'expected_result':str(result)})
    receipt=cx.interrupt_after_worker(parent,child,result,2400,clock.check)
    if cx.live(parent['pid']) or (root/'writer.lock').exists() or not cx.no_gpu_owners():
        raise RuntimeError('Previous cost writer/GPU not fully released')
    stop=read(cost/'controller-stop.json')
    if stop['type']!='KeyboardInterrupt':raise RuntimeError('Previous cost parent had a real failure')
    write(out/'handoff-complete.json',{**receipt,'expected_operational_interrupt':True,
                                     'old_stop_sha256':sha(cost/'controller-stop.json')})

class CandidateGuard:
    def __init__(self,clock):self.clock=clock;self.started=time.monotonic()
    def check(self,*args,**kwargs):
        self.clock.check()
        if time.monotonic()-self.started>=600:raise RuntimeError('MX1 candidate watchdog')

def candidate_worker(path,expected):
    a,root,cost,out,clock,binding=verified(path,expected)
    if cx.live(a['previous_parent']['pid']) or not cx.no_gpu_owners():raise RuntimeError('Old cost/GPU still live')
    from qstreams_attn_transfer_run.plan import qualification_plan
    from qstreams_attn_transfer_run import qualification as q
    import torch
    jobs=qualification_plan()['jobs'];idx=next(i for i,j in enumerate(jobs) if j['job_key']==TARGET)
    guard=CandidateGuard(clock)
    fn=candidate_function(guard)
    # The allocator has a physical safety guard; all numerical operations are originals.
    q.require_gpu();total=torch.cuda.get_device_properties(0).total_memory
    if total<RESERVED+int(.75*2**30):raise RuntimeError('Insufficient physical memory headroom')
    torch.cuda.set_per_process_memory_fraction(RESERVED/total)
    try:
        row=fn(out/'candidate-run',path,expected,root/'data-binding.json',idx)
    finally:
        write(out/'candidate-whole-memory.json',{'at':utc(),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
             'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'allocated_limit_bytes':ALLOCATED,
             'reserved_limit_bytes':RESERVED,'no_sampling_or_timing_hooks':True})
    write(out/'candidate-complete.json',{'at':utc(),'status':row['status'],'row_sha256':sha(out/'candidate-run/qualification'/TARGET/'result.json')})

def effective_rows(original,new,memory):
    if len(original)!=66 or len({r['job_key'] for r in original})!=66:raise RuntimeError('66 unique original results required')
    prior=next(r for r in original if r['job_key']==TARGET)
    if prior['status']!='oom' or '26 GiB allocated cap' not in prior.get('error',''):
        raise RuntimeError('Only the declared prior memory failure can be supplemented')
    if any(r['status']!='passed' for r in original if r['job_key']!=TARGET):
        raise RuntimeError('Another original failure cannot be silently supplemented')
    if new['job_key']!=TARGET or new['status']!='passed':raise RuntimeError('New resource-qualified candidate failed')
    for key in ('family','mode','micro_batch','seed'):
        if prior[key]!=new[key]:raise RuntimeError('Supplement changes candidate identity')
    if memory['peak_allocated_bytes']>=ALLOCATED or memory['peak_reserved_bytes']>=RESERVED:
        raise RuntimeError('New candidate exceeds MX1 resource limits')
    if not memory.get('no_sampling_or_timing_hooks'):raise RuntimeError('Instrumented timing cannot enter selection/quote')
    return [new if r['job_key']==TARGET else r for r in original]

def admission(a,root,cost,out,expected):
    from qstreams_attn_transfer_run.plan import common_runtime
    from qstreams_attn_transfer_run.identity import validate_identity
    original=cx.candidate_admission(root)  # All old identities and sidecars remain checked.
    folder=out/'candidate-run/qualification'/TARGET
    new=read(folder/'result.json');identity=read(folder/'identity.json');validate_identity(identity)
    if identity['authorization']!=expected or identity['source']!=cx.SCIENCE:
        raise RuntimeError('New candidate authority/source identity differs')
    if not new['resume_next_update_exact'] or not new['branch_opening_passed']:raise RuntimeError('New GPU resume/opening missing')
    side=read(folder/'checkpoint.sha256.json')
    if side['sha256']!=new['checkpoint_sha256'] or side['bytes']!=new['final_bytes'] or (folder/'checkpoint.pt').stat().st_size!=side['bytes']:
        raise RuntimeError('New candidate checkpoint sidecar/stat differs')
    rows=effective_rows(original['receipts'],new,read(out/'candidate-whole-memory.json'))
    selected=common_runtime(rows);folders={};files={}
    for row in rows:
        f=folder if row['job_key']==TARGET else root/'qualification'/row['job_key']
        folders[row['job_key']]=str(f)
        files[row['job_key']]={'result_sha256':sha(f/'result.json'),'identity_sha256':sha(f/'identity.json')}
    totals={str(m):sum(max(r['seconds_per_step_repeats']) for r in rows if r['micro_batch']==m) for m in (32,16)}
    return {'at':utc(),'source':cx.SCIENCE,'original_plan':cx.PLAN,'memory_amendment':'MX1',
      'resource_limits':{'allocated_bytes':ALLOCATED,'reserved_bytes':RESERVED},'micro_batch':selected,
      'receipts':rows,'candidate_folders':folders,'files':files,'sum_conservative_step_seconds':totals,
      'original_receipts_unchanged':True,'original_oom_preserved':True,'resource_authorization_sha256':expected,
      'uniform_all33_policy':True,'instrumented_MP1_timing_used':False,'production_training_authorized':False}

def cost_worker(path,expected,job,admission_sha):
    a,root,cost,out,clock,binding=verified(path,expected)
    if sha(out/'candidate-admission.json')!=admission_sha:raise RuntimeError('MX1 admission SHA changed')
    v=read(out/'candidate-admission.json');matches=[r for r in v['receipts'] if r['job_key']==job and r['micro_batch']==v['micro_batch']]
    if len(matches)!=1 or matches[0]['status']!='passed':raise RuntimeError('Not a selected qualified candidate')
    folder=Path(v['candidate_folders'][job]);row=matches[0]
    for name,key in [('result.json','result_sha256'),('identity.json','identity_sha256')]:
        if sha(folder/name)!=v['files'][job][key]:raise RuntimeError('Bound candidate changed')
    from qstreams_attn_transfer_run.state import build_model
    from qstreams_attn_transfer_run.storage import load_checkpoint
    from qstreams_attn_transfer_run.data import dataset
    from qstreams_attn_transfer_run.diagnostics import observational
    from qstreams_v2_32.training import configure_numerics,score
    from qstreams_v2_32.audits import require_gpu
    from qstreams_v2_32.data import BatchStream
    import torch
    require_gpu();configure_numerics(1001,'cuda')
    identity=read(folder/'identity.json');model=build_model(identity,'cuda');state=load_checkpoint(folder/'checkpoint.pt')
    if state['identity']!=identity:raise RuntimeError('Cost checkpoint identity changed')
    model.load_state_dict(state['model'],strict=True)
    with observational(model):value=score(model,BatchStream(dataset(binding,'dev',8388608),0,1,shuffle=False),ledger=clock,phase='qualification')
    result={'seconds':value['seconds'],'tokens':value['tokens'],'identity_sha256':identity['sha256'],
        'at':utc(),'purpose':'qualification cost only','original_source':cx.SCIENCE,'resource_amendment_sha256':expected,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
    cx.validate_cost_result(result,identity['sha256'])
    if result['peak_allocated_bytes']>=ALLOCATED or result['peak_reserved_bytes']>=RESERVED:
        raise RuntimeError('Full-dev memory exceeded approved MX1 policy')
    write(out/'costs'/job/'full-dev-cost.json',result)

def run_child(out,clock,action,path,expected,job=None,admission_sha=None):
    directory=out/'candidate-process' if action=='candidate' else out/'costs'/job
    if directory.exists():raise FileExistsError('Previously attempted MX1 job; no automatic retry')
    directory.mkdir(parents=True)
    if not cx.no_gpu_owners():raise RuntimeError('GPU owner before MX1 worker')
    clock.check();limit=600 if action=='candidate' else 2400
    args=[sys.executable,'-B',str(Path(__file__).resolve()),action,'--authorization',str(path),'--sha',expected]
    if job:args+=['--job',job,'--admission-sha',admission_sha]
    with (directory/'worker.log').open('xb') as log:
        child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
        write(directory/'launch.json',{'at':utc(),'pid':child.pid,'arguments':args,'watchdog_seconds':limit})
        try:code=child.wait(timeout=min(limit,clock.remaining_seconds()))
        except subprocess.TimeoutExpired:
            child.kill();child.wait();write(directory/'stop.json',{'at':utc(),'reason':'watchdog_or_original15h','automatic_retry':False})
            raise RuntimeError('MX1 worker resource limit; no retry')
    if code:raise RuntimeError(f'MX1 {action} failed exit={code}; no retry')

def controller(path,expected):
    a,root,cost,out,clock,binding=verified(path,expected)
    write(out/'controller.lock',{'at':utc(),'pid':os.getpid()})
    try:
        handoff(a,root,cost,out,clock)
        from qstreams_attn_transfer_run.storage import writer
        with writer(root,'qualification_memory_mx1'):
            run_child(out,clock,'candidate',path,expected)
            v=admission(a,root,cost,out,expected);write(out/'candidate-admission.json',v)
            rows=v['receipts']
            for i,row in enumerate(rows):
                if row['micro_batch']!=v['micro_batch']:continue
                job=row['job_key'];identity=read(Path(v['candidate_folders'][job])/'identity.json')
                options=[cost/'costs'/job/'full-dev-cost.json',root/'qualification'/job/'full-dev-cost.json']
                reuse=[p for p in options if p.exists()]
                if len(reuse)>1:raise RuntimeError('Duplicate completed cost sources')
                if reuse:
                    result=read(reuse[0]);cx.validate_cost_result(result,identity['sha256'])
                    write(out/'costs'/job/'reused.json',{'path':str(reuse[0]),'sha256':sha(reuse[0]),'at':utc()})
                else:
                    run_child(out,clock,'cost',path,expected,job,sha(out/'candidate-admission.json'))
                    result=read(out/'costs'/job/'full-dev-cost.json')
                rows[i]={**row,'full_dev_seconds':result['seconds']}
            write(out/'qualification-cost-inputs.json',{**v,'receipts':rows,'at':utc(),
              'status':'qualification_and_measured_cost_inputs_complete','qualification_elapsed_hours':clock.elapsed()/3600,
              'production_training_authorized':False})
        write(out/'controller-complete.json',{'at':utc(),'cost_jobs':33,'status':'completed'})
    except BaseException as e:
        write(out/'controller-stop.json',{'at':utc(),'type':type(e).__name__,'error':str(e),'automatic_retry':False});raise
    finally:(out/'controller.lock').unlink()

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['control','candidate','cost'])
    p.add_argument('--authorization',type=Path,required=True);p.add_argument('--sha',required=True)
    p.add_argument('--job');p.add_argument('--admission-sha');a=p.parse_args()
    if a.action=='control':controller(a.authorization,a.sha)
    elif a.action=='candidate':candidate_worker(a.authorization,a.sha)
    else:cost_worker(a.authorization,a.sha,a.job,a.admission_sha)
if __name__=='__main__':main()
