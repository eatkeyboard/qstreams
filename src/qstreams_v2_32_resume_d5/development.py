"""Reuse exact D3/D4 work; exclude HC compile and rerun all three HC LRs eager."""
from copy import deepcopy
from pathlib import Path
from qstreams_v2_32.artifacts import atomic_json, read_json, stage, Ledger, utc
from qstreams_v2_32.config import CONDITIONS, LEARNING_RATES, PILOT_TOKENS
from qstreams_v2_32.workflow import identity, immutable, select_learning_rates, pilot_key, quote
from qstreams_v2_32.jobs import JobFailure
from qstreams_v2_32_logging.runtime import run_job
from .resource import authorization, sha, BASE

FALLBACK = 'L32_HC'
TAIL_RESERVE_SECONDS = 7*3600  # Six hours qualification/delivery plus one depth allowance; rechecked below.


def inherited(root, name, lineage):
    p = Path(root)/'jobs'/(name+'.result.json')
    if sha(p) != lineage['job_results'].get(p.name): raise RuntimeError('Inherited job receipt changed: '+name)
    row = read_json(p)
    if row['source'] != BASE or row['status'] != 'complete': raise RuntimeError('Cannot reuse failed job: '+name)
    return row


def can_reuse_qualification(row, lr, runtime, checkpoint, checksum):
    return bool(row and row['lr']==lr and row['runtime']==runtime and
                row['checkpoint']==checkpoint and row['checkpoint_sha256']==checksum)


def pilot_estimate(execution, old_pilot):
    return PILOT_TOKENS//32768*execution['budget_step_seconds'] + 3*max(
        old_pilot['initial_dev']['seconds'], old_pilot['final_dev']['seconds'])+60


def develop(root):
    from qstreams_v2_32.stages import preflight
    root=Path(root); auth,anchor=authorization(root); ledger=Ledger(root); ledger.check()
    env=preflight(root); lineage=read_json(root/'lineage-d5.json')
    for n,h in lineage['job_results'].items():
        if sha(root/'jobs'/n)!=h:raise RuntimeError('Preserved job changed: '+n)
    for n,h in lineage['metadata_files'].items():
        if sha(root/n)!=h:raise RuntimeError('Preserved development identity changed: '+n)
    with stage(root,'development-d5'):
        science=identity(root); immutable(root/'development-d5/identity.json',science)
        atomic_json(root/'development-d5/environment.json',env)
        if sha(root/'development-d4/execution-selection.json')!=lineage['execution_selection_sha256']:
            raise RuntimeError('Prior execution selection changed')
        executions=deepcopy(read_json(root/'development-d4/execution-selection.json'))
        failure_path=root/'jobs/d4-selected-validation-L32_HC.result.json'
        failed=read_json(failure_path)
        if (sha(failure_path)!=lineage['job_results'][failure_path.name] or failed['status']!='failed' or
            failed['kind']!='correctness' or failed['arguments']['condition']!=FALLBACK or
            failed['arguments']['runtime']['compiled'] is not True):raise RuntimeError('Expected retained compiler candidate failure absent')
        eager=inherited(root,'refine-'+FALLBACK+'-0',lineage)['result']
        screen=inherited(root,'screen-'+FALLBACK+'-0-m16',lineage)['result']
        if (eager['runtime']['compiled'] or eager['runtime']['micro_batch']!=16 or
            eager['runtime']!=screen['runtime'] or screen.get('validation',{}).get('passed') is not True or
            eager['peak_allocated_bytes']>=26*2**30):raise RuntimeError('Fallback was not a qualified eager candidate')
        executions[FALLBACK]=eager
        immutable(root/'development-d5/excluded-compiled-hc.json',{
            'status':'excluded','reason_kind':'correctness','failed_job_sha256':sha(failure_path),
            'failed_runtime':failed['arguments']['runtime'],'replacement_runtime':eager['runtime'],
            'formula_precision_threshold_change':False,'new_lr_runs':3})
        atomic_json(root/'development-d5/execution-selection.json',executions)
        prior_selection=read_json(root/'development-d4/learning-rate-selection.json')
        prior_qual=read_json(root/'development-d4/qualification-progress.json')['conditions']
        old_hc=inherited(root,'pilot-'+FALLBACK+'-'+pilot_key(1e-3),lineage)['result']
        each=pilot_estimate(eager,old_hc);ledger.affordability(3*each+TAIL_RESERVE_SECONDS)
        results={};pilot_paths={};inherited_jobs=[]
        for c in CONDITIONS:
            for index,lr in enumerate(LEARNING_RATES):
                ledger.check()
                if c.key!=FALLBACK:
                    name=lineage['pilot_jobs'][c.key][pilot_key(lr)];row=inherited(root,name,lineage)
                    if (row['arguments']['runtime']!=executions[c.key]['runtime'] or
                        row['arguments']['lr']!=lr or row['arguments']['tokens']!=PILOT_TOKENS):
                        raise RuntimeError('Inherited pilot configuration differs')
                    result=row['result'];path=row['arguments']['run_directory']+'/final.pt';inherited_jobs.append(name)
                else:
                    directory=f'development-d5/pilots/{c.key}/{pilot_key(lr)}'
                    args={'mode':'train','condition':c.key,'runtime':eager['runtime'],'lr':lr,'tokens':PILOT_TOKENS,
                          'run_directory':directory,'remaining_seconds':(3-index)*each+TAIL_RESERVE_SECONDS,
                          'step_seconds':eager['budget_step_seconds'],'expected_backend':eager['backend']}
                    try:result=run_job(root,f'd5-pilot-{c.key}-{pilot_key(lr)}',args)
                    except JobFailure as exc:
                        if exc.receipt['kind']!='nonfinite':raise
                        result={'status':'unqualified','nonfinite_events':1,'evidence':exc.receipt}
                        atomic_json(root/directory/'unqualified.json',result)
                    path=directory+'/final.pt'
                results[c.key,lr]=result;pilot_paths[c.key,lr]=path
        selection=select_learning_rates(results)
        atomic_json(root/'development-d5/learning-rate-selection.json',selection)
        changed=[c.key for c in CONDITIONS if selection['selected'][c.key]!=prior_selection['selected'][c.key]]
        atomic_json(root/'development-d5/reselection.json',{'changed_conditions':changed,'old_selection':prior_selection,
                    'new_selection':selection,'inherited_pilot_jobs':inherited_jobs,'hc_all_three_rerun':True})
        result={'status':'complete','identity':science,'conditions':{},'learning_rates':selection,'at':utc(),
                'recovery':'D5 authorized eager fallback','resource_authorization_sha256':sha(root/'authorization-d5.json'),
                'operations_source':auth['resume_source'],'inherited_qualifications':[]}
        new_times=[]
        for c in CONDITIONS:
            ledger.check();lr=selection['selected'][c.key];execution=executions[c.key]
            weights=pilot_paths[c.key,lr];checksum=read_json((root/weights).with_suffix('.sha256.json'))['sha256']
            prior=prior_qual.get(c.key)
            if can_reuse_qualification(prior,lr,execution['runtime'],weights,checksum):
                inherited_rows={}
                for kind in ('validation','audit','performance','overhead'):
                    name=lineage['qualification_jobs'][c.key][kind]
                    receipt=inherited(root,name,lineage)
                    if (receipt['arguments']['condition']!=c.key or receipt['arguments']['checkpoint']!=weights or
                        receipt['arguments']['runtime']!=execution['runtime']):
                        raise RuntimeError('Qualification job does not bind selected identity: '+name)
                    inherited_rows[kind]=receipt['result']
                if (inherited_rows['performance']!=prior['performance'] or inherited_rows['overhead']!=prior['overhead'] or
                    inherited_rows['validation']['backend']!=prior['backend'] or
                    inherited_rows['validation']['inference_backends']!=prior['inference_backends'] or
                    inherited_rows['audit']['numerical_status']!=prior['audit_status']):
                    raise RuntimeError('Qualification summary does not match preserved job results: '+c.key)
                result['conditions'][c.key]=prior;result['inherited_qualifications'].append(c.key)
            else:
                args={'condition':c.key,'runtime':execution['runtime'],'checkpoint':weights}
                v=run_job(root,f'd5-selected-validation-{c.key}',{**args,'mode':'validate'},timeout=600 if execution['runtime']['compiled'] else None)
                audit_file=f'development-d5/audits/{c.key}.json'
                a=run_job(root,f'd5-selected-audit-{c.key}',{**args,'mode':'audit','receipt':audit_file})
                p=run_job(root,f'd5-selected-performance-{c.key}',{**args,'mode':'profile','warmup':20,'steps':80,'repeats':3})
                o=run_job(root,f'd5-selected-overhead-{c.key}',{**args,'mode':'overhead',
                    'run_setup_seconds':max(0,p['job_wall_seconds']-300*p['mean_step_seconds'])})
                result['conditions'][c.key]={'lr':lr,'runtime':execution['runtime'],'checkpoint':weights,
                    'checkpoint_sha256':checksum,'performance':p,'backend':v['backend'],
                    'inference_backends':v['inference_backends'],'audit_file':audit_file,
                    'audit_status':a['numerical_status'],'audit_seconds':a['seconds']+v['seconds'],'overhead':o}
                new_times.append(sum(x['job_wall_seconds'] for x in (v,a,p,o)))
            atomic_json(root/'development-d5/qualification-progress.json',result)
            remaining=len(CONDITIONS)-len(result['conditions'])
            if remaining:
                # Actual completed new qualification durations, plus explicit
                # unmeasured depth/delivery reserve. Never credit unfinished work.
                per=max(new_times,default=1200.)
                ledger.affordability(remaining*per+2*3600)
        if identity(root)!=science:raise RuntimeError('Development identity changed')
        for n,h in lineage['job_results'].items():
            if sha(root/'jobs'/n)!=h:raise RuntimeError('Old job changed during recovery: '+n)
        atomic_json(root/'development-d5/result.json',result)
        immutable(root/'development/result.json',result)
        q=quote(root,result)
        atomic_json(root/'status.json',{'status':q['formal_status'],'quote_sha256':q['sha256'],
                                      'depth_gpu':'not_run','formal_authorized':False,'at':utc()})
        return q
