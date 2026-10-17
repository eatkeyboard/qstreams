"""Explicit engineering amendment; reuse compiled HC/MHC pilots, never overwrite failures."""
from copy import deepcopy
from pathlib import Path
from qstreams_v2_32.artifacts import atomic_json, read_json, stage, Ledger, utc
from qstreams_v2_32.config import CONDITIONS, LEARNING_RATES, PILOT_TOKENS
from qstreams_v2_32.workflow import identity, immutable, select_learning_rates, pilot_key, quote
from qstreams_v2_32.jobs import JobFailure
from qstreams_v2_32_logging.runtime import run_job
from .resource import authorization, sha, BASE

from .policy import POLICY
FALLBACK = None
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
    env=preflight(root); lineage=read_json(root/'lineage-d6.json')
    for n,h in lineage['job_results'].items():
        if sha(root/'jobs'/n)!=h:raise RuntimeError('Preserved job changed: '+n)
    for n,h in lineage['metadata_files'].items():
        if sha(root/n)!=h:raise RuntimeError('Preserved development identity changed: '+n)
    with stage(root,'development-d6'):
        science=identity(root); immutable(root/'development-d6/identity.json',science)
        atomic_json(root/'development-d6/environment.json',env)
        if sha(root/'development-d4/execution-selection.json')!=lineage['execution_selection_sha256']:
            raise RuntimeError('Prior execution selection changed')
        executions=deepcopy(read_json(root/'development-d4/execution-selection.json'))
        prior_selection=read_json(root/'development-d5/learning-rate-selection.json')
        prior_qual=read_json(root/'development-d5/qualification-progress.json')['conditions']
        atomic_json(root/'development-d6/execution-selection.json',executions)
        ledger.affordability(TAIL_RESERVE_SECONDS)
        results={};pilot_paths={};inherited_jobs=[]
        for c in CONDITIONS:
            for lr in LEARNING_RATES:
                ledger.check()
                name=lineage['pilot_jobs'][c.key][pilot_key(lr)];row=inherited(root,name,lineage)
                args=row['arguments']
                if (args['condition']!=c.key or args['runtime']!=executions[c.key]['runtime'] or
                    args['lr']!=lr or args['tokens']!=PILOT_TOKENS):
                    raise RuntimeError('Inherited pilot configuration differs')
                results[c.key,lr]=row['result'];pilot_paths[c.key,lr]=args['run_directory']+'/final.pt'
                inherited_jobs.append(name)
        selection=select_learning_rates(results)
        atomic_json(root/'development-d6/learning-rate-selection.json',selection)
        changed=[c.key for c in CONDITIONS if selection['selected'][c.key]!=prior_selection['selected'][c.key]]
        atomic_json(root/'development-d6/reselection.json',{'changed_conditions':changed,'old_selection':prior_selection,
                    'new_selection':selection,'inherited_pilot_jobs':inherited_jobs,'new_lr_runs':0,'policy':POLICY})
        result={'status':'complete','identity':science,'conditions':{},'learning_rates':selection,'at':utc(),
                'recovery':'D6 authorized compiled readmission and engineering tolerance amendment','policy':POLICY,'resource_authorization_sha256':sha(root/'authorization-d6.json'),
                'operations_source':auth['resume_source'],'inherited_qualifications':[]}
        # Fresh fixed-input evidence, before any candidate is readmitted.
        # Both jobs are bounded and operate on copies without saving model changes.
        impacts={}
        for key in POLICY['diagnostic']['conditions']:
            weights=pilot_paths[key,selection['selected'][key]]
            impacts[key]=run_job(root,'d6-impact-'+key,{'mode':'d6-impact','condition':key,
                'runtime':executions[key]['runtime'],'checkpoint':weights,
                'receipt':'development-d6/impact/'+key+'.json'})
            atomic_json(root/'development-d6/impact-progress.json',impacts)
        result['impact_jobs']={k:'d6-impact-'+k for k in impacts}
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
                v=run_job(root,f'd6-selected-validation-{c.key}',{**args,'mode':'validate'},timeout=600 if execution['runtime']['compiled'] else None)
                audit_file=f'development-d6/audits/{c.key}.json'
                a=run_job(root,f'd6-selected-audit-{c.key}',{**args,'mode':'audit','receipt':audit_file})
                p=run_job(root,f'd6-selected-performance-{c.key}',{**args,'mode':'profile','warmup':20,'steps':80,'repeats':3})
                o=run_job(root,f'd6-selected-overhead-{c.key}',{**args,'mode':'overhead',
                    'run_setup_seconds':max(0,p['job_wall_seconds']-300*p['mean_step_seconds'])})
                result['conditions'][c.key]={'lr':lr,'runtime':execution['runtime'],'checkpoint':weights,
                    'checkpoint_sha256':checksum,'performance':p,'backend':v['backend'],
                    'inference_backends':v['inference_backends'],'audit_file':audit_file,
                    'audit_status':a['numerical_status'],'execution_tolerance':v.get('execution_tolerance_policy'),'original_execution_gradient_passed':v.get('original_execution_gradient_passed'),'audit_seconds':a['seconds']+v['seconds'],'overhead':o}
                new_times.append(sum(x['job_wall_seconds'] for x in (v,a,p,o)))
            atomic_json(root/'development-d6/qualification-progress.json',result)
            remaining=len(CONDITIONS)-len(result['conditions'])
            if remaining:
                # Actual completed new qualification durations, plus explicit
                # unmeasured depth/delivery reserve. Never credit unfinished work.
                per=max(new_times,default=1200.)
                ledger.affordability(remaining*per+2*3600)
        if identity(root)!=science:raise RuntimeError('Development identity changed')
        for n,h in lineage['job_results'].items():
            if sha(root/'jobs'/n)!=h:raise RuntimeError('Old job changed during recovery: '+n)
        atomic_json(root/'development-d6/result.json',result)
        immutable(root/'development/result.json',result)
        q=quote(root,result)
        atomic_json(root/'development-d6/quote-completeness.json',{'quote_complete':False,'base_quote_sha256':q['sha256'],'pending':['depth GPU correctness/time/resident AdamW/integration','complete quote and delivery backup'],'formal_authorized':False})
        atomic_json(root/'status.json',{'status':q['formal_status'],'quote_sha256':q['sha256'],
                                      'depth_gpu':'not_run','formal_authorized':False,'at':utc()})
        return q
