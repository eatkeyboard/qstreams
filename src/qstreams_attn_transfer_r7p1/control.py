"""R7 P1: approved290h, exact18 order, frozen qualified runtime."""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, shutil, signal, subprocess, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
from qstreams_attn_transfer.config import STEPS, TARGETS
from qstreams_attn_transfer_r7run.catalog import run_order,core_variant,CONDITIONS
from qstreams_attn_transfer_r7run.identity import source_manifest, file_sha, digest
from qstreams_attn_transfer_r7run.plan import qualification_plan, common_runtime
from qstreams_attn_transfer_r7run.storage import read_json as read, write_json as write, append_json, writer, utc, load_checkpoint
from qstreams_attn_transfer_r7run.data import validate_binding, dataset
from qstreams_attn_transfer_r7p1.runtime import make_identity,validate_identity,validate_freeze
from qstreams_attn_transfer_r7p1 import runtime as execution

SCIENCE='1e84cf80199551feb600ada882c79dca400ea1d130f4a6f928300545bfa8b69d'
PLAN='4b13e267cd8f9652e09a5955528406625d7c1e8e668c90d10e7151431a3297d3'
CLOCK='ad13bb12b8445490e91957aaa9036675192060ac0dd3df34eb8e24748bb3e60b'
ANCHOR='2026-10-01T05:24:11.139456Z'
DATA='188bc492598b0f3ac047fd89120ee867e633f69e46bb162b8da929d9801ac269'
ACCEPT='c2a3edb6353fd2de8d522eede0ea0e2785c41663b1fd4b00d3cc1edad2dd6140'
GIB=2**30
TRAIN_PARTS=('training','periodic_dev','checkpoint','diagnostics')

def require(value, message):
    if not value: raise RuntimeError(message)

class Budget:
    """Supplemental290 view of the sole original clock; never creates an anchor."""
    def __init__(self, root, auth, auth_sha, clock, clock_sha, *, now=None, monotonic=None):
        require(auth.get('approved') is True and bool(auth.get('human_authorization')),
                'Matching explicit production approval required')
        require(auth.get('cap_hours')==290 and auth.get('clock_reset') is False and
                auth.get('idle_exclusions') is False and auth.get('F1_hours_transferred')==0,
                'Approved total290, original clock, no exclusions required')
        require(clock_sha==CLOCK and auth.get('original_clock_sha256')==CLOCK and
                datetime.fromisoformat(clock['start'])==datetime.fromisoformat(ANCHOR) and
                auth.get('original_anchor')==ANCHOR, 'Original AT1 anchor changed')
        self.root=Path(root);self.authorization=auth_sha;self.source=SCIENCE;self.phase='train'
        self.cap_hours=290.;self.start=datetime.fromisoformat(ANCHOR)
        self._now=now or (lambda:datetime.now(timezone.utc));self._mono=monotonic or time.monotonic
        self._initial=(self._now()-self.start).total_seconds();self._began=self._mono()
        require(self._initial>=0,'Clock before original anchor');self.check()
    def elapsed(self):
        return max((self._now()-self.start).total_seconds(),self._initial+self._mono()-self._began)
    def remaining_seconds(self):return self.cap_hours*3600-self.elapsed()
    def check(self,*args,reserve_seconds=0,**kwargs):
        require(math.isfinite(reserve_seconds) and reserve_seconds>=0,'Invalid budget reserve')
        require(self.remaining_seconds()>reserve_seconds,'AT1 total290h exhausted or remaining work uncovered; stop and preserve')
    def snapshot(self):
        return {'at':utc(),'start':ANCHOR,'cap_hours':290,'used_hours':self.elapsed()/3600,
                'remaining_hours':self.remaining_seconds()/3600,'old_clock_sha256':CLOCK,
                'authorization_sha256':self.authorization,'idle_exclusions':False,'F1_hours_transferred':0}

def key(row):return f"{row['seed']}-{row['family']}-{row['mode']}"

def verified(auth_path, expected_sha, *, frozen=True, freeze_sha=None):
    execution.APPROVED=None
    auth_path=Path(auth_path);require(file_sha(auth_path)==expected_sha,'Production authorization SHA changed')
    a=read(auth_path);r=Path(a['original_artifacts']);o=Path(a['production_artifacts']);s=Path(a['production_source'])
    require(auth_path.resolve()==(o/'authorization.json').resolve(),'Unexpected authorization path')
    require(a['schema']=='at1-r7p1-authorization' and a['phase']=='train' and a['human_authorization']==
            '\u63d0\u5347\u4e00\u4e0bgpu\u9884\u7b97\uff0c\u628a\u6211\u4eec\u6700\u540e\u4e00\u7ec4\u8dd1\u5b8c','Explicit R7 approval required')
    require(a['source']==SCIENCE and a['plan_sha256']==PLAN,'Scientific identities changed')
    require(source_manifest()['sha256']==SCIENCE and qualification_plan()['sha256']==PLAN,'Scientific source/plan changed')
    require(execution.manifest()['sha256']==a['production_manifest_sha256'],'Production runtime source changed')
    require(file_sha(s/'source-manifest.json')==a['operations_manifest_sha256'],'Production operations manifest changed')
    for n,h in read(s/'source-manifest.json')['files'].items():require(file_sha(s/n)==h,'Production source changed: '+n)
    for p,h in a['fixed_small_inputs'].items():require(file_sha(Path(p))==h,'Fixed input changed: '+p)
    require(file_sha(r/'qualification-clock.json')==CLOCK and file_sha(r/'data-binding.json')==DATA,'Original clock/data changed')
    binding=validate_binding(r/'data-binding.json')
    require(a['resource_limits']=={'allocated_bytes':28*GIB,'reserved_bytes':30*GIB},'Qualified uniform memory policy required')
    require(not a['SA1_inherited'] and not a['SA2_inherited'] and not a['F1_amendments_inherited'],'No scoring amendment inheritance')
    costs=read(o/'qualification-cost-inputs.json');require(common_runtime(costs['receipts'])==32,'All6 qualifications required')
    require(read(o/'QUALIFICATION_COST_REVIEW.json')['status']=='passed','Independent qualification/cost review missing')
    for row in costs['receipts']:
        d=Path(row['candidate_folder'])
        require(file_sha(d/'result.json')==row['result_file_sha256'],'Candidate binding changed')
        require(read(d/'identity.json')['sha256']==row['identity_sha256'],'Candidate identity changed')
        side=read(d/'checkpoint.sha256.json')
        require(side['sha256']==row['checkpoint_sha256'] and side['bytes']==row['final_bytes']==(d/'checkpoint.pt').stat().st_size,'Qualified checkpoint stat/sidecar')
        require(file_sha(d/'full-dev-cost.json')==row['full_dev_cost_file_sha256'],'Full8M timing changed')
    accepted=read(o/'accepted144-acceptance.json')
    require(file_sha(o/'accepted144-acceptance.json')==ACCEPT and accepted['delivery_complete'],'Accepted144 prerequisite')
    require(file_sha(o/'accepted144-report.json')==a['accepted144_report_sha256'],'Accepted144 report changed')
    g=Budget(o,a,expected_sha,read(r/'qualification-clock.json'),CLOCK)
    f=read(o/'freeze.json') if frozen else None
    if frozen:
        require(freeze_sha is not None and file_sha(o/'freeze.json')==freeze_sha,'Explicit launch freeze SHA differs')
        require(f['production_manifest_sha256']==a['production_manifest_sha256'] and f['resource_limits']==a['resource_limits'],'Frozen execution changed')
        require(f['authorization_sha256']==expected_sha and f['run_order']==run_order(),'Frozen approval/order changed')
        require(f['qualification_receipts']==costs['receipts'],'Frozen measured receipts changed')
        require(f['complete_quote']==read(o/'complete18-quote.json'),'Frozen complete quote changed')
        require(f['original_clock_sha256']==CLOCK and f['original_anchor']==ANCHOR and f['cap_hours']==290,'Frozen original budget changed')
        require(f['final_numeric_failure_policy']=='record_stop_no_automatic_relaxation_or_retry' and f['all_final_audits_before_final_dev'],'Final admission policy changed')
        for origin in ('local','cloud'):
            require(file_sha(o/(origin+'-cpu.json'))==f[origin+'_cpu_sha256'] and read(o/(origin+'-cpu.json'))['passed'],'CPU prerequisite')
        require(f['execution_by_condition']=={str(i):execution.contract(i) for i in range(6)},'Qualified production paths')
    execution.APPROVED=expected_sha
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
    require(0<=score_done<=audit_done<=train_done<=18,'Invalid sequential progress')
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
    return {'at':utc(),'schema':'at1-r7-final-dev-admission-p1','status':'passed','models':rows,'count':18,
            'freeze_sha256':file_sha(o/'freeze.json'),'numerical_thresholds_unchanged':True,
            'CE1_EA1_inherited':False,'SA1_SA2_inherited':False,'dev_execution':'eager batch1 fp32 head','targets':8388608}

def worker(action, auth_path, expected_sha, index, freeze_sha):
    import torch
    from qstreams_v2_32.audits import require_gpu
    from qstreams_v2_32.config import ModelConfig,TrainConfig,RuntimeConfig
    from qstreams_v2_32.data import BatchStream
    from qstreams_v2_32.training import configure_numerics,score,optimizer_for
    from qstreams_v2_32.backend import backend_receipt
    from qstreams_attn_transfer_r7p1.runtime import build_model,restore,audit,training_function
    from qstreams_attn_transfer_r7run.state import finite_tree
    from qstreams_attn_transfer_r7run.numerical import inference_backend_receipt
    ALLOCATED,RESERVED=28*GIB,30*GIB
    require(action in ('train','audit','score') and 0<=index<18,'Invalid formal worker')
    a,r,o,g,b,f,costs=verified(auth_path,expected_sha,freeze_sha=freeze_sha)
    require(read(r/'writer.lock')['pid']==os.getppid() and read(o/'writer.lock')['pid']==os.getppid(),'Unique parent writer missing')
    row=run_order()[index];execution.require_environment(CONDITIONS.index((row['family'],row['mode'])));folder=o/'runs'/key(row);jobdir=o/'jobs'/f'{action}-{index:03d}'
    require(read(jobdir/'launch.json')['parent_pid']==os.getppid(),'Worker launch not owned by parent')
    env=require_gpu();require(env==f['gpu_environment'],'Frozen GPU environment changed')
    total=torch.cuda.get_device_properties(0).total_memory
    require(total>=RESERVED+.75*GIB,'Physical memory reserve insufficient')
    torch.cuda.set_per_process_memory_fraction(RESERVED/total)
    configure_numerics(row['seed'],'cuda')
    identity=make_identity(row['family'],row['mode'],ModelConfig(layers=16),
        TrainConfig(variant=core_variant(row['family']),seed=row['seed'],lr=.001,nominal_tokens=TARGETS),
        RuntimeConfig(micro_batch=32),source=SCIENCE,data=b,
        environment={'gpu':env,'operations_manifest_sha256':a['operations_manifest_sha256'],
                     'production_manifest_sha256':a['production_manifest_sha256'],'resource_limits':a['resource_limits']},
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
            require(declared['status']=='passed' and declared['count']==18 and declared['freeze_sha256']==identity['freeze'],'All18 final audit admission required')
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
            out=o/'audits'/key(row);out.mkdir(parents=True,exist_ok=False)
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
    allocator=execution.allocator_receipt()
    require(allocator['backend']=='native' and allocator['settings'].get('expandable_segments') is False,'Actual allocator changed')
    write(jobdir/'allocator.json',allocator,exclusive=True)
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
    with writer(r,'r7-production-p1'),writer(o,'r7-production-p1'):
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
                    args=[sys.executable,'-B','-m','qstreams_attn_transfer_r7p1',phase,'--authorization',str(auth_path),'--sha',expected_sha,'--freeze-sha',freeze_sha,'--index',str(index)]
                    worker_env=execution.environment_for(CONDITIONS.index((row['family'],row['mode'])),env)
                    supervise(args,worker_env,Path(__file__).parent,o/'jobs'/f'{phase}-{index:03d}',g,timeout)
                    if phase=='train':result_complete(o/'runs'/current);train_done+=1
                    elif phase=='audit':audit_done+=1
                    else:score_done+=1
                write(o/f'{phase}-complete.json',{'at':utc(),'count':18,'budget':g.snapshot()},exclusive=True)
            from qstreams_attn_transfer_r7p1.report import make_report
            g.check();make_report(o,f,g)
            write(o/'controller-complete.json',{'at':utc(),'status':'awaiting_independent_review_backup_and_visual_acceptance',
                'train_complete':train_done,'audit_complete':audit_done,'score_complete':score_done,'budget':g.snapshot(),
                'delivery_complete':False,'pending':['independent_CPU_arithmetic','18final_unique_backup','second_process_SHA_and_state','all_figures_HTML_visual','final_acceptance']},exclusive=True)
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
