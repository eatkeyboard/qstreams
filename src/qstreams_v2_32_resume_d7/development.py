"""Reuse HC eager; independently observe mHC, then continue the authorized development."""
from copy import deepcopy
from pathlib import Path
from qstreams_v2_32.artifacts import atomic_json, read_json, stage, Ledger, utc
from qstreams_v2_32.config import CONDITIONS, LEARNING_RATES, PILOT_TOKENS
from qstreams_v2_32.workflow import identity, immutable, select_learning_rates, pilot_key, quote
from qstreams_v2_32.jobs import JobFailure
from qstreams_v2_32_logging.runtime import run_job
from qstreams_v2_32_resume_d6.development import inherited, can_reuse_qualification, pilot_estimate
from .resource import authorization, sha
from .policy import POLICY, runtime_decision


def qualified_eager(root, lineage):
    key='L32_MHC'
    eager=inherited(root,'refine-'+key+'-0',lineage)['result']
    screen=inherited(root,'screen-'+key+'-0-m16',lineage)['result']
    if (eager['runtime']['compiled'] or eager['runtime']['micro_batch']!=16 or
        eager['runtime']!=screen['runtime'] or not screen.get('validation',{}).get('passed') or
        eager['peak_allocated_bytes']>=26*2**30):
        raise RuntimeError('MHC eager candidate lacks the original qualification')
    return eager


def qualification_bound(root,lineage):
    times=[]
    for jobs in lineage['qualification_jobs'].values():
        times.append(sum(inherited(root,n,lineage)['result']['job_wall_seconds'] for n in jobs.values()))
    return max(times,default=1200.)


def develop(root):
    from qstreams_v2_32.stages import preflight
    root=Path(root); auth,_=authorization(root); ledger=Ledger(root); ledger.check()
    env=preflight(root); lineage=read_json(root/'lineage-d7.json')
    for n,h in lineage['job_results'].items():
        if sha(root/'jobs'/n)!=h:raise RuntimeError('Preserved job changed: '+n)
    for n,h in lineage['metadata_files'].items():
        if sha(root/n)!=h:raise RuntimeError('Preserved identity changed: '+n)
    with stage(root,'development-d7'):
        science=identity(root); immutable(root/'development-d7/identity.json',science)
        atomic_json(root/'development-d7/environment.json',env)
        executions=deepcopy(read_json(root/'development-d5/execution-selection.json'))
        if sha(root/'development-d5/execution-selection.json')!=lineage['execution_selection_sha256']:
            raise RuntimeError('Expected D5 HC/gate eager execution selection changed')
        if executions['L32_HC']['runtime']['compiled'] or executions['L32_F_G_bal']['runtime']['compiled']:
            raise RuntimeError('HC and gate must retain qualified eager runtimes')
        prior_selection=read_json(root/'development-d5/learning-rate-selection.json')
        prior_qual=read_json(root/'development-d5/qualification-progress.json')['conditions']
        per=qualification_bound(root,lineage)
        closing=7*per+POLICY['tail_reserve_seconds']
        ledger.affordability(POLICY['diagnostic']['wall_cap_seconds']+closing)
        results={};paths={};inherited_jobs=[]
        for c in CONDITIONS:
            for lr in LEARNING_RATES:
                name=lineage['pilot_jobs'][c.key][pilot_key(lr)]; row=inherited(root,name,lineage); args=row['arguments']
                if (args['condition']!=c.key or args['runtime']!=executions[c.key]['runtime'] or
                    args['lr']!=lr or args['tokens']!=PILOT_TOKENS): raise RuntimeError('Inherited pilot identity mismatch')
                results[c.key,lr]=row['result']; paths[c.key,lr]=args['run_directory']+'/final.pt';inherited_jobs.append(name)
        initial=select_learning_rates(results)
        key='L32_MHC'; weights=paths[key,initial['selected'][key]]
        atomic_json(root/'development-d7/execution-selection.json',executions)
        atomic_json(root/'development-d7/pre-diagnostic-selection.json',initial)
        try:
            impact=run_job(root,'d7-impact-'+key,{'mode':'d7-impact','condition':key,
                'runtime':executions[key]['runtime'],'checkpoint':weights,
                'receipt':'development-d7/impact/'+key+'.json'},timeout=POLICY['diagnostic']['wall_cap_seconds'])
        except JobFailure as exc:
            if exc.receipt.get('kind') not in ('diagnostic_timeout','compile_timeout','oom'): raise
            impact={'status':'incomplete','reason':exc.receipt.get('kind'),'evidence':exc.receipt,
                    'measurement_retried':False,'harm_conclusion':'undetermined'}
        decision=runtime_decision(impact)
        atomic_json(root/'development-d7/impact-decision.json',{'decision':decision,'policy':POLICY,
            'impact_status':impact['status'],'impact_job':'d7-impact-'+key,
            'checkpoint':weights,'at':utc(),'old_failures_retained':True})
        new_lr=[]
        if not decision['compiled_supported']:
            eager=qualified_eager(root,lineage)
            each=pilot_estimate(eager,results[key,.001]); ledger.affordability(3*each+closing)
            executions[key]=eager
            atomic_json(root/'development-d7/excluded-compiled-mhc.json',{'status':'excluded',
                'reason':decision,'runtime':eager['runtime'],'new_lr_runs':3,'no_threshold_relaxation':True})
            atomic_json(root/'development-d7/execution-selection.json',executions)
            for index,lr in enumerate(LEARNING_RATES):
                directory=f'development-d7/pilots/{key}/{pilot_key(lr)}'
                args={'mode':'train','condition':key,'runtime':eager['runtime'],'lr':lr,'tokens':PILOT_TOKENS,
                    'run_directory':directory,'remaining_seconds':(3-index)*each+closing,
                    'step_seconds':eager['budget_step_seconds'],'expected_backend':eager['backend']}
                name=f'd7-pilot-{key}-{pilot_key(lr)}'
                try: result=run_job(root,name,args)
                except JobFailure as exc:
                    if exc.receipt['kind']!='nonfinite':raise
                    result={'status':'unqualified','nonfinite_events':1,'evidence':exc.receipt}
                    atomic_json(root/directory/'unqualified.json',result)
                results[key,lr]=result;paths[key,lr]=directory+'/final.pt';new_lr.append(name)
        selection=select_learning_rates(results)
        atomic_json(root/'development-d7/learning-rate-selection.json',selection)
        changed=[c.key for c in CONDITIONS if selection['selected'][c.key]!=prior_selection['selected'][c.key]]
        atomic_json(root/'development-d7/reselection.json',{'changed_conditions':changed,'old_selection':prior_selection,
            'new_selection':selection,'inherited_pilot_jobs':inherited_jobs,'new_pilot_jobs':new_lr,
            'superseded_compiled_mhc_pilots_retained':bool(new_lr)})
        result={'status':'complete','identity':science,'conditions':{},'learning_rates':selection,'at':utc(),
            'recovery':'D7 HC eager and bounded observational mHC decision','policy':POLICY,
            'impact_decision':decision,'resource_authorization_sha256':sha(root/'authorization-d7.json'),
            'operations_source':auth['resume_source'],'inherited_qualifications':[]}
        pending=[]
        for c in CONDITIONS:
            lr=selection['selected'][c.key]; execution=executions[c.key];weights=paths[c.key,lr]
            checksum=read_json((root/weights).with_suffix('.sha256.json'))['sha256'];prior=prior_qual.get(c.key)
            if not can_reuse_qualification(prior,lr,execution['runtime'],weights,checksum):
                pending.append((c,lr,execution,weights,checksum));continue
            rows={kind:inherited(root,lineage['qualification_jobs'][c.key][kind],lineage) for kind in ('validation','audit','performance','overhead')}
            for row in rows.values():
                a=row['arguments']
                if a['condition']!=c.key or a['checkpoint']!=weights or a['runtime']!=execution['runtime']:
                    raise RuntimeError('Reused qualification does not bind the selected identity')
            if (rows['performance']['result']!=prior['performance'] or rows['overhead']['result']!=prior['overhead'] or
                rows['validation']['result']['backend']!=prior['backend'] or
                rows['validation']['result']['inference_backends']!=prior['inference_backends'] or
                rows['audit']['result']['numerical_status']!=prior['audit_status']):
                raise RuntimeError('Preserved qualification summary differs from source receipts')
            result['conditions'][c.key]=prior;result['inherited_qualifications'].append(c.key)
        atomic_json(root/'development-d7/qualification-progress.json',result)
        ledger.affordability(len(pending)*per+POLICY['tail_reserve_seconds'])
        for index,(c,lr,execution,weights,checksum) in enumerate(pending):
            ledger.check();args={'condition':c.key,'runtime':execution['runtime'],'checkpoint':weights}
            v=run_job(root,f'd7-selected-validation-{c.key}',{**args,'mode':'validate'},timeout=600 if execution['runtime']['compiled'] else None)
            audit_file=f'development-d7/audits/{c.key}.json'
            a=run_job(root,f'd7-selected-audit-{c.key}',{**args,'mode':'audit','receipt':audit_file})
            p=run_job(root,f'd7-selected-performance-{c.key}',{**args,'mode':'profile','warmup':20,'steps':80,'repeats':3})
            o=run_job(root,f'd7-selected-overhead-{c.key}',{**args,'mode':'overhead',
                'run_setup_seconds':max(0,p['job_wall_seconds']-300*p['mean_step_seconds'])})
            result['conditions'][c.key]={'lr':lr,'runtime':execution['runtime'],'checkpoint':weights,'checkpoint_sha256':checksum,
                'performance':p,'backend':v['backend'],'inference_backends':v['inference_backends'],
                'audit_file':audit_file,'audit_status':a['numerical_status'],
                'execution_tolerance':v.get('execution_tolerance_policy'),
                'original_execution_gradient_passed':v.get('original_execution_gradient_passed'),
                'audit_seconds':a['seconds']+v['seconds'],'overhead':o}
            per=max(per,sum(x['job_wall_seconds'] for x in (v,a,p,o)))
            atomic_json(root/'development-d7/qualification-progress.json',result)
            ledger.affordability((len(pending)-index-1)*per+POLICY['tail_reserve_seconds'])
        if identity(root)!=science:raise RuntimeError('Scientific identity changed')
        for n,h in lineage['job_results'].items():
            if sha(root/'jobs'/n)!=h:raise RuntimeError('Old job changed during recovery')
        atomic_json(root/'development-d7/result.json',result);immutable(root/'development/result.json',result)
        q=quote(root,result)
        atomic_json(root/'development-d7/quote-completeness.json',{'quote_complete':False,'base_quote_sha256':q['sha256'],
            'pending':['depth GPU correctness/time/resident AdamW/integration','complete quote and delivery backup'],
            'formal_authorized':False})
        atomic_json(root/'status.json',{'status':q['formal_status'],'quote_sha256':q['sha256'],
            'depth_gpu':'not_run','formal_authorized':False,'at':utc()})
        return q
