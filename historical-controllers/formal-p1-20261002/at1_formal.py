"""AT1 P1: approved190h, one frozen99 queue, immutable science and MX1 resource policy."""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, shutil, signal, subprocess, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
from qstreams_attn_transfer.config import run_order, STEPS, TARGETS
from qstreams_attn_transfer_run.identity import source_manifest, file_sha, digest, PROTOCOL_SHA, make_identity, validate_identity
from qstreams_attn_transfer_run.plan import qualification_plan, common_runtime
from qstreams_attn_transfer_run.storage import read_json as read, write_json as write, append_json, writer, utc, load_checkpoint
from qstreams_attn_transfer_run.data import validate_binding, dataset
from qstreams_attn_transfer_run.freeze import validate_freeze

SCIENCE='63afdc7839fc364a8ddff92697e80a828701868e19d9b5c4c50d329dba87c871'
PLAN='0c619ef66525824c3d26d5b7e7d038c6eaf00957ccf1a4fcaceeba1b7a12cd1b'
CLOCK='ad13bb12b8445490e91957aaa9036675192060ac0dd3df34eb8e24748bb3e60b'
ANCHOR='2026-10-01T05:24:11.139456Z'
DATA='188bc492598b0f3ac047fd89120ee867e633f69e46bb162b8da929d9801ac269'
QUOTE='fb6b90e0369b53510d72983652d9ba3af5cda321318da472642fecf259b4af59'
COST='f8671c78fe0855d86f6b1f1eb2be8e542bdcc16ab6bf12c51045c87935f4c6a9'
REVIEW='86a52e006f0b9cd6fb2b153b400df635f6e84ffbf703ab39d85282e27a00d1ae'
GIB=2**30
TRAIN_PARTS=('training','periodic_dev','checkpoint','diagnostics')

def require(value, message):
    if not value: raise RuntimeError(message)

class Budget:
    """Supplemental190 view of the sole original clock; never creates an anchor."""
    def __init__(self, root, auth, auth_sha, clock, clock_sha, *, now=None, monotonic=None):
        require(auth.get('approved') is True and bool(auth.get('human_authorization')),
                'Matching explicit production approval required')
        require(auth.get('cap_hours')==190 and auth.get('clock_reset') is False and
                auth.get('idle_exclusions') is False and auth.get('F1_hours_transferred')==0,
                'Approved total190, original clock, no exclusions required')
        require(clock_sha==CLOCK and auth.get('original_clock_sha256')==CLOCK and
                datetime.fromisoformat(clock['start'])==datetime.fromisoformat(ANCHOR) and
                auth.get('original_anchor')==ANCHOR, 'Original AT1 anchor changed')
        self.root=Path(root);self.authorization=auth_sha;self.source=SCIENCE;self.phase='train'
        self.cap_hours=190.;self.start=datetime.fromisoformat(ANCHOR)
        self._now=now or (lambda:datetime.now(timezone.utc));self._mono=monotonic or time.monotonic
        self._initial=(self._now()-self.start).total_seconds();self._began=self._mono()
        require(self._initial>=0,'Clock before original anchor');self.check()
    def elapsed(self):
        return max((self._now()-self.start).total_seconds(),self._initial+self._mono()-self._began)
    def remaining_seconds(self):return self.cap_hours*3600-self.elapsed()
    def check(self,*args,reserve_seconds=0,**kwargs):
        require(math.isfinite(reserve_seconds) and reserve_seconds>=0,'Invalid budget reserve')
        require(self.remaining_seconds()>reserve_seconds,'AT1 total190h exhausted or remaining work uncovered; stop and preserve')
    def snapshot(self):
        return {'at':utc(),'start':ANCHOR,'cap_hours':190,'used_hours':self.elapsed()/3600,
                'remaining_hours':self.remaining_seconds()/3600,'old_clock_sha256':CLOCK,
                'authorization_sha256':self.authorization,'idle_exclusions':False,'F1_hours_transferred':0}

def key(row):return f"{row['seed']}-{row['family']}-{row['mode']}"

def verified(auth_path, expected_sha, *, frozen=True, freeze_sha=None):
    auth_path=Path(auth_path);require(file_sha(auth_path)==expected_sha,'Production authorization SHA changed')
    a=read(auth_path);r=Path(a['original_artifacts']);o=Path(a['production_artifacts']);s=Path(a['production_source'])
    require(auth_path.resolve()==(o/'authorization.json').resolve(),'Unexpected authorization path')
    require(a['schema']=='at1-formal-p1-authorization' and a['phase']=='train','Wrong production authorization')
    require(a['source']==SCIENCE and a['plan_sha256']==PLAN and a['protocol_sha256']==PROTOCOL_SHA,
            'Original scientific identities changed')
    require(source_manifest()['sha256']==SCIENCE and qualification_plan()['sha256']==PLAN,'Scientific source/plan changed')
    require(file_sha(s/'source-manifest.json')==a['operations_manifest_sha256'],'P1 source manifest changed')
    for n,h in read(s/'source-manifest.json')['files'].items():require(file_sha(s/n)==h,'P1 source changed: '+n)
    for p,h in a['fixed_small_inputs'].items():require(file_sha(Path(p))==h,'Fixed input changed: '+p)
    require(file_sha(r/'qualification-clock.json')==CLOCK and file_sha(r/'data-binding.json')==DATA,'Old clock/data bytes changed')
    binding=validate_binding(r/'data-binding.json')
    mx=read(r/'memory-extension-mx1/authorization.json')
    for n,h in mx['fixed_inputs'].items():require(file_sha(r/n)==h,'MX1 prior input changed: '+n)
    ms=Path(mx['extension_source'])
    require(file_sha(ms/'source-manifest.json')==mx['extension_manifest_sha256'],'MX1 source manifest changed')
    for n,h in read(ms/'source-manifest.json')['files'].items():require(file_sha(ms/n)==h,'MX1 source changed: '+n)
    require(a['resource_limits']=={'allocated_bytes':28*GIB,'reserved_bytes':30*GIB},'Uniform MX1 resource policy required')
    require(file_sha(o/'complete-99-quote.json')==QUOTE and file_sha(o/'QUALIFICATION_COST_REVIEW.json')==REVIEW,'Quote/review changed')
    costs=read(r/'memory-extension-mx1/qualification-cost-inputs.json')
    require(file_sha(r/'memory-extension-mx1/qualification-cost-inputs.json')==COST,'Measured cost inputs changed')
    require(common_runtime(costs['receipts'])==32 and len(costs['receipts'])==66,'Common qualified micro32 required')
    for job,folder in costs['candidate_folders'].items():
        for name,field in [('result.json','result_sha256'),('identity.json','identity_sha256')]:
            require(file_sha(Path(folder)/name)==costs['files'][job][field],'Qualification identity changed: '+job)
    g=Budget(o,a,expected_sha,read(r/'qualification-clock.json'),CLOCK)
    f=read(o/'freeze.json') if frozen else None
    if frozen:
        require(freeze_sha is not None and file_sha(o/'freeze.json')==freeze_sha,'Explicit launch freeze SHA differs')
        require(f['operations_manifest_sha256']==a['operations_manifest_sha256'] and f['resource_limits']==a['resource_limits'], 'Frozen resource/operations identity differs')
        require(f['authorization_sha256']==expected_sha and f['run_order']==run_order(),'Freeze authorization/order changed')
        require(f['qualification_receipts']==costs['receipts'],'Frozen measured receipts changed')
        require(f['complete_quote']==read(o/'complete-99-quote.json'),'Frozen quote changed')
        require(f['original_clock_sha256']==CLOCK and f['original_anchor']==ANCHOR and f['cap_hours']==190,'Frozen original budget changed')
        require(f['final_numeric_failure_policy']=='record_stop_no_automatic_relaxation_or_retry','Final audit policy changed')
        require(f['all_final_audits_before_final_dev'] is True,'Final dev admission order changed')
        require(file_sha(o/'cloud-cpu.json')==f['cloud_cpu_sha256'] and read(o/'cloud-cpu.json')['passed'] is True,'Cloud CPU evidence missing')
        require(file_sha(o/'local-cpu.json')==f['local_cpu_sha256'] and read(o/'local-cpu.json')['passed'] is True,'Local CPU evidence missing')
    return a,r,o,g,binding,f,costs

def gpu_idle():
    owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    require(not owners,'Another GPU owner exists: '+owners)

def compare_backend(actual, expected, part):
    # The digest is checked separately; all observed operators and execution fields must match.
    left={k:v for k,v in actual.items() if k!='sha256'}
    right={k:v for k,v in expected.items() if k!='sha256'}
    if 'sha256' in actual:require(actual['sha256']==digest(left),'Backend receipt digest changed')
    require(left==right,'Frozen '+part+' backend/precision/determinism changed')

def result_complete(folder, identity=None):
    result=read(folder/'result.json');ident=read(folder/'identity.json')
    validate_identity(ident)
    if identity is not None:require(ident==identity,'Run identity changed')
    require(result['status']=='complete' and result['steps']==STEPS and result['tokens']==TARGETS and
            result['nonfinite_events']==0 and result['complete_model_optimizer_rng_cursor'] is True and
            result['identity_sha256']==ident['sha256'],'Incomplete formal run')
    side=read(folder/'final.sha256.json')
    require(result['final_sha256']==side['sha256'] and (folder/'final.pt').stat().st_size==side['bytes'],'Final sidecar/stat changed')
    require(len(list(folder.glob('step-*.pt')))==2,'Latest two rolling checkpoints required')
    require(result['diagnostics_done']==[0,916,4578,STEPS] and
            all((folder/f'analysis-{n}.json').exists() for n in result['diagnostics_done']),'Missing four diagnostics')
    require(read(folder/'branch-opening.json')['passed'] is True,'Branch opening missing')
    return result

def remaining_cost(quote, train_done, audit_done, score_done):
    require(0<=score_done<=audit_done<=train_done<=99,'Invalid sequential progress')
    raw=0.
    for i,row in enumerate(quote['rows']):
        p=row['seconds'];raw+=p['backup']
        if i>=train_done:raw+=sum(p[k] for k in TRAIN_PARTS)
        if i>=audit_done:raw+=p['final_audit']
        if i>=score_done:raw+=p['full_dev']
    return 1.25*raw+4*3600

def admission(o,f):
    rows=[]
    for row in run_order():
        folder=o/'runs'/key(row);result=result_complete(folder)
        auditfile=o/'audits'/key(row)/'result.json';v=read(auditfile)
        require(v['status']=='passed' and v['numeric_passed'] is True and v['non_CE_hard_checks_passed'] is True,
                'Final numerical qualification failed; preserve receipts, no silent scoring admission')
        require(v['identity_sha256']==result['identity_sha256'] and v['final_sha256']==result['final_sha256'], 'Final audit/model binding mismatch')
        rows.append({'run':key(row),'identity_sha256':v['identity_sha256'],'final_sha256':v['final_sha256'],'audit_sha256':file_sha(auditfile)})
    return {'at':utc(),'schema':'at1-final-dev-admission-p1','status':'passed','models':rows,'count':99,
            'freeze_sha256':file_sha(o/'freeze.json'),'numerical_thresholds_unchanged':True,
            'CE1_EA1_inherited':False,'dev_execution':'eager batch1 fp32 head','targets':8388608}

def worker(action, auth_path, expected_sha, index, freeze_sha):
    import torch
    from qstreams_v2_32.audits import require_gpu
    from qstreams_v2_32.config import ModelConfig,TrainConfig,RuntimeConfig
    from qstreams_v2_32.data import BatchStream
    from qstreams_v2_32.training import configure_numerics,score,optimizer_for
    from qstreams_v2_32.backend import backend_receipt
    from qstreams_attn_transfer_run.state import build_model,restore,finite_tree
    from qstreams_attn_transfer_run.numerical import audit,inference_backend_receipt
    from memory_policy_mx1 import training_function,install_cache,ALLOCATED,RESERVED
    require(action in ('train','audit','score') and 0<=index<99,'Invalid formal worker')
    a,r,o,g,b,f,costs=verified(auth_path,expected_sha,freeze_sha=freeze_sha)
    require(read(r/'writer.lock')['pid']==os.getppid() and read(o/'writer.lock')['pid']==os.getppid(),'Unique parent writer missing')
    row=run_order()[index];folder=o/'runs'/key(row);jobdir=o/'jobs'/f'{action}-{index:03d}'
    require(read(jobdir/'launch.json')['parent_pid']==os.getppid(),'Worker launch not owned by parent')
    env=require_gpu();require(env==f['gpu_environment'],'Frozen GPU environment changed')
    total=torch.cuda.get_device_properties(0).total_memory
    require(total>=RESERVED+.75*GIB,'Physical memory reserve insufficient')
    torch.cuda.set_per_process_memory_fraction(RESERVED/total)
    configure_numerics(row['seed'],'cuda')
    identity=make_identity(row['family'],row['mode'],ModelConfig(layers=16),
        TrainConfig(variant=row['family'],seed=row['seed'],lr=.001,nominal_tokens=TARGETS),
        RuntimeConfig(micro_batch=32),source=SCIENCE,data=b,
        environment={'gpu':env,'operations_manifest_sha256':a['operations_manifest_sha256'],
                     'MX1_authorization_sha256':a['MX1_authorization_sha256'],'resource_limits':a['resource_limits']},
        phase='train',authorization=expected_sha,freeze=file_sha(o/'freeze.json'))
    validate_freeze(f,identity,g)
    expected=next(v['backend'] for v in costs['receipts'] if v['family']==row['family'] and v['mode']==row['mode'] and v['micro_batch']==32)
    started=time.monotonic();base_check=g.check
    def check(*args,**kwargs):
        base_check(*args,**kwargs)
        require(torch.cuda.max_memory_allocated()<ALLOCATED and torch.cuda.max_memory_reserved()<RESERVED,'MX1 whole-worker memory ceiling exceeded')
    g.check=check
    def training_backend(model,x,y):
        v=backend_receipt(model,x,y);compare_backend(v,expected['training'],'training');check();return v
    if action=='train':
        value=training_function()(folder,identity,dataset(b,'train',TARGETS),dataset(b,'dev',1048576),
            device='cuda',guard=g,backend_check=training_backend)
        result_complete(folder,identity)
    else:
        result=result_complete(folder,identity)
        if action=='score':
            declared=read(o/'evaluation-admission.json')
            require(declared['status']=='passed' and declared['count']==99 and declared['freeze_sha256']==identity['freeze'],'All99 final audit admission required')
            for item in declared['models']:
                require(file_sha(o/'audits'/item['run']/'result.json')==item['audit_sha256'],'Final audit changed after admission')
            require({x['run'] for x in declared['models']}=={key(x) for x in run_order()},'Incomplete final admission inventory')
        state=load_checkpoint(folder/'final.pt')
        model=build_model(identity,'cuda');train=TrainConfig(**identity['train'])
        optimizer=optimizer_for(model,train,fused=True)
        stream=BatchStream(dataset(b,'train',TARGETS),train.seed,32,prefetch=0,pin_memory=True)
        restored,_=restore(state,model,optimizer,stream,identity)
        require(restored==STEPS and state['diagnostics_done']==[0,916,4578,STEPS],'Final full-state restore incomplete')
        del state,optimizer;gc.collect()
        if action=='audit':
            install_cache();out=o/'audits'/key(row);out.mkdir(parents=True,exist_ok=False)
            x,y,_=stream._read(0);x=x.token_ids.cuda();y=y.token_ids.cuda()
            actual={'training':training_backend(model,x,y),'inference':inference_backend_receipt(model,x[:1])}
            compare_backend(actual['inference'],expected['inference'],'inference/cache')
            write(out/'backend.json',actual,exclusive=True)
            numeric=audit(model,(x,y),dataset(b,'dev',1048576),check=g.check)
            check();write(out/'numerical.json',numeric,exclusive=True)
            value={'at':utc(),'status':'passed' if numeric['passed'] else 'numerical_failure',
                'numeric_passed':numeric['passed'],'non_CE_hard_checks_passed':True,
                'identity_sha256':identity['sha256'],'final_sha256':result['final_sha256'],
                'full_state_restore_validated':True,'seconds':time.monotonic()-started,
                'limits':numeric['limits'],'backend_sha256':file_sha(out/'backend.json'),
                'numerical_sha256':file_sha(out/'numerical.json')}
            write(out/'result.json',value,exclusive=True)
            # Finite failures are recorded distinctly and never changed to passed.
            # Complete the fixed audit inventory, then admission will stop if any failed.
        else:
            out=o/'scores'/key(row);out.mkdir(parents=True,exist_ok=False)
            with torch.no_grad():value=score(model,BatchStream(dataset(b,'dev',8388608),0,1,shuffle=False,prefetch=0,pin_memory=True),ledger=g,phase='final-dev',collect=True)
            check();require(value['tokens']==8388608,'Full dev targets changed')
            values=value.pop('sample_ce');ids=value.pop('window_ids')
            require(len(values)==8192 and ids.tolist()==list(range(8192)),'Dev windows differ')
            write(out/'windows.json',{'window_ids':ids.tolist(),'sample_ce':values.tolist(),'targets_per_window':1024},exclusive=True)
            value.update({'at':utc(),'status':'complete','family':row['family'],'mode':row['mode'],'seed':row['seed'],
                'identity_sha256':identity['sha256'],'final_sha256':result['final_sha256'],
                'admission_sha256':file_sha(o/'evaluation-admission.json'),'execution':'eager','micro_batch':1,
                'head_precision':'fp32','windows_sha256':file_sha(out/'windows.json')})
            write(out/'result.json',value,exclusive=True)
    write(jobdir/'complete.json',{'at':utc(),'action':action,'index':index,'run':key(row),'seconds':time.monotonic()-started,
        'identity_sha256':identity['sha256'],'status':value['status'],'budget':g.snapshot()},exclusive=True)

def supervise(args, env, cwd, jobdir, guard, watchdog_seconds):
    """One launch only, no scientific retry; timeout/parent interruption terminates child."""
    jobdir.mkdir(parents=True,exist_ok=False)
    launch={'at':utc(),'parent_pid':os.getpid(),'arguments':args,'watchdog_seconds':watchdog_seconds}
    write(jobdir/'launch.json',launch,exclusive=True)
    started=time.monotonic();p=None
    try:
        with (jobdir/'worker.log').open('xb') as log:
            p=subprocess.Popen(args,env=env,cwd=cwd,stdout=log,stderr=subprocess.STDOUT)
            write(jobdir/'process.json',{'pid':p.pid,'parent_pid':os.getpid(),'at':utc()},exclusive=True)
            while p.poll() is None:
                guard.check();require(time.monotonic()-started<watchdog_seconds,'Formal job watchdog exceeded')
                time.sleep(2)
            require(p.returncode==0,'Formal child failed, no automatic retry: '+str(p.returncode))
        require((jobdir/'complete.json').exists(),'Missing complete worker receipt')
    except BaseException as exc:
        if p is not None and p.poll() is None:
            if os.name=='nt':p.terminate()
            else:p.send_signal(signal.SIGINT)
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=15)
        write(jobdir/'stop.json',{'at':utc(),'error':f'{type(exc).__name__}: {exc}','child_pid':p.pid if p else None,'returncode':p.returncode if p else None},exclusive=True)
        raise

def control(auth_path, expected_sha, freeze_sha):
    a,r,o,g,b,f,costs=verified(auth_path,expected_sha,freeze_sha=freeze_sha)
    require(not (o/'controller-start.json').exists(),'Controller already attempted; no implicit restart')
    gpu_idle()
    for p in a['prior_writer_locks']:
        require(not Path(p).exists(),'Prior writer/backup lock present')
    g.check(reserve_seconds=remaining_cost(f['complete_quote'],0,0,0))
    require(shutil.disk_usage(r).free>=f['cloud_new_needed_bytes'],'Formal storage reserve not covered')
    env=os.environ.copy();env.update(read(o/'environment.json'))
    train_done=audit_done=score_done=0;phase='train';current=None
    with writer(r,'formal-p1'),writer(o,'formal-p1'):
        write(o/'controller-start.json',{'at':utc(),'pid':os.getpid(),'authorization_sha256':expected_sha,'freeze_sha256':file_sha(o/'freeze.json'),'budget':g.snapshot()},exclusive=True)
        try:
            for phase in ('train','audit','score'):
                if phase=='score':write(o/'evaluation-admission.json',admission(o,f),exclusive=True)
                for index,row in enumerate(run_order()):
                    current=key(row);a2,r2,o2,g2,b2,f2,c2=verified(auth_path,expected_sha,freeze_sha=freeze_sha)
                    require(f2==f and b2==b,'Frozen context changed mid-queue')
                    reserve=remaining_cost(f['complete_quote'],train_done,audit_done,score_done)
                    g.check(reserve_seconds=reserve);gpu_idle()
                    write(o/'queue.json',{'at':utc(),'status':'running','phase':phase,'index':index,'run':current,
                        'train_complete':train_done,'audit_complete':audit_done,'score_complete':score_done,
                        'budget':g.snapshot(),'remaining_quote_hours':reserve/3600,'projected_total_hours':g.elapsed()/3600+reserve/3600})
                    quoted=f['complete_quote']['rows'][index]['seconds']
                    timeout=max(1800,3*sum(quoted[n] for n in TRAIN_PARTS)+600) if phase=='train' else (600 if phase=='audit' else 2400)
                    args=[sys.executable,'-B',str(Path(__file__).resolve()),phase,'--authorization',str(auth_path),'--sha',expected_sha,'--freeze-sha',freeze_sha,'--index',str(index)]
                    supervise(args,env,Path(__file__).parent,o/'jobs'/f'{phase}-{index:03d}',g,timeout)
                    if phase=='train':result_complete(o/'runs'/current);train_done+=1
                    elif phase=='audit':audit_done+=1
                    else:score_done+=1
                write(o/f'{phase}-complete.json',{'at':utc(),'count':99,'budget':g.snapshot()},exclusive=True)
            from at1_report import make_report
            g.check();make_report(o,f,g)
            write(o/'controller-complete.json',{'at':utc(),'status':'awaiting_independent_review_backup_and_visual_acceptance',
                'train_complete':train_done,'audit_complete':audit_done,'score_complete':score_done,'budget':g.snapshot(),
                'delivery_complete':False,'pending':['independent_CPU_arithmetic','99final_unique_backup','second_process_SHA_and_state','all_figures_HTML_visual','final_acceptance']},exclusive=True)
            write(o/'queue.json',read(o/'controller-complete.json'))
        except BaseException as exc:
            failure={'at':utc(),'phase':phase,'run':current,'error':f'{type(exc).__name__}: {exc}',
                'train_complete':train_done,'audit_complete':audit_done,'score_complete':score_done,'budget':g.snapshot(),'traceback':traceback.format_exc()}
            write(o/'controller-stop.json',failure,exclusive=True);write(o/'queue.json',{'status':'stopped',**failure});raise

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['control','train','audit','score']);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--sha',required=True);p.add_argument('--freeze-sha',required=True);p.add_argument('--index',type=int)
    x=p.parse_args()
    if x.action=='control':control(x.authorization,x.sha,x.freeze_sha)
    else:worker(x.action,x.authorization,x.sha,x.index,x.freeze_sha)
if __name__=='__main__':main()
