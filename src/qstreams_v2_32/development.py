"""32-layer revision: fresh models, unchanged scientific formulas, measured coverage admission."""
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone
from qstreams_v2_32.artifacts import atomic_json, read_json, archive_source, stage, Ledger, utc
from qstreams_v2_32.config import CONDITIONS, BY_KEY, LEARNING_RATES, PILOT_TOKENS, RuntimeConfig
from qstreams_v2_32.jobs import run_job, JobFailure
from qstreams_v2_32.profiling import choose
from qstreams_v2_32.workflow import identity, immutable, select_learning_rates, pilot_key, quote
from .costs import pilot_cost, profiling_admission


def candidate(root,name,args):
    try:return run_job(root,name,args,timeout=600 if args['runtime']['compiled'] else None)
    except JobFailure as exc:
        allowed={'oom'}|({'compile_timeout','compiler','correctness'} if args['runtime']['compiled'] else set())
        if exc.receipt['kind'] not in allowed:raise
        row={'status':'excluded','runtime':args['runtime'],'condition':args['condition'],
             'reason':exc.receipt,'qualification':'not_run'}
        atomic_json(root/'development/excluded'/f'{name}.json',row)
        return row


def develop(root):
    from .stages import preflight
    root=Path(root);ledger=Ledger(root);ledger.check();env=preflight(root)
    with stage(root,'development'):
        science=identity(root);immutable(root/'development/identity.json',science)
        atomic_json(root/'development/environment.json',env)
        if not (root/'development/source.zip').exists():archive_source(root/'development/source.zip')
        executions={};smokes={}
        for c in CONDITIONS:
            ledger.check();feasible=None
            for micro in (32,16,8,4,2,1):
                rt=asdict(RuntimeConfig(micro_batch=micro))
                r=candidate(root,f'probe-{c.key}-m{micro}',{'condition':c.key,'mode':'profile','warmup':0,'steps':1,'repeats':1,'runtime':rt})
                if r['status']=='complete':feasible=micro;break
            if feasible is None:raise RuntimeError('No feasible eager microbatch: '+c.key)
            d=f'development/smoke/{c.key}'
            smoke=run_job(root,f'smoke-{c.key}',{'mode':'train','condition':c.key,'runtime':asdict(RuntimeConfig(micro_batch=feasible)),
                          'lr':3e-4,'tokens':128*32768,'run_directory':d})
            if not smoke.get('branch_opening_passed'):raise RuntimeError('Branch opening failed: '+c.key)
            smokes[c.key]=smoke;screens=[];weights=d+'/final.pt'
            for micro in sorted({feasible,max(1,feasible//2)},reverse=True):
                for compiled in (False,True):
                    rt=asdict(RuntimeConfig(micro_batch=micro,compiled=compiled))
                    screens.append(candidate(root,f'screen-{c.key}-{int(compiled)}-m{micro}',
                        {'mode':'profile','condition':c.key,'runtime':rt,'checkpoint':weights,'warmup':10,'steps':30,'repeats':1,'validate':True}))
            refinements=[]
            for compiled in (False,True):
                eligible=[r for r in screens if r['status']=='complete' and r['runtime']['compiled']==compiled]
                if not eligible:continue
                fastest=choose(eligible)
                refinements.append(candidate(root,f'refine-{c.key}-{int(compiled)}',
                    {'mode':'profile','condition':c.key,'runtime':fastest['runtime'],'checkpoint':weights,'warmup':20,'steps':80,'repeats':3,'validate':False}))
            executions[c.key]=choose(refinements)
            atomic_json(root/'development/execution-selection.json',executions)
            costs=pilot_cost(executions,smokes)
            if len(executions)<13:
                next_seconds=max(900.,smoke.get('job_wall_seconds',smoke['elapsed_seconds'])+
                                 2*max(r['wall_seconds'] for r in refinements if r['status']=='complete'))
                anchor=read_json(root/'resume-anchor-d2.json')
                elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(anchor['started'])).total_seconds()/3600
                admission=profiling_admission(ledger.summary()['used_hours'],costs['known_raw_seconds'],elapsed,next_seconds)
                atomic_json(root/'development/partial-cost-d2.json',{**costs,**admission,'at':utc()})
                if not admission['feasible']:
                    from qstreams_v2_32.budget import Deadline
                    raise Deadline('Bounded profiling stage cannot preserve measured work and closing reserve')
            else:
                atomic_json(root/'development/execution-phase-complete-d2.json',{'conditions':list(executions),'at':utc(),'costs':costs})
                ledger.affordability(costs['known_raw_seconds']+6*3600)
        total=costs['known_raw_seconds']; consumed=0.;results={}
        costmap={r['condition']:r['raw_seconds']/3 for r in costs['rows']}
        for c in CONDITIONS:
            execution=executions[c.key]
            for lr in LEARNING_RATES:
                ledger.check();d=f'development/pilots/{c.key}/{pilot_key(lr)}'
                args={'mode':'train','condition':c.key,'runtime':execution['runtime'],'lr':lr,'tokens':PILOT_TOKENS,
                      'run_directory':d,'remaining_seconds':total-consumed+6*3600,'step_seconds':execution['budget_step_seconds'],
                      'expected_backend':execution['backend']}
                try:result=run_job(root,f'pilot-{c.key}-{pilot_key(lr)}',args)
                except JobFailure as exc:
                    if exc.receipt['kind']!='nonfinite':raise
                    result={'status':'unqualified','nonfinite_events':1,'evidence':exc.receipt}
                    atomic_json(root/d/'unqualified.json',result)
                results[c.key,lr]=result;consumed+=costmap[c.key]
        selection=select_learning_rates(results);atomic_json(root/'development/learning-rate-selection.json',selection)
        result={'status':'complete','identity':science,'conditions':{},'learning_rates':selection,'at':utc()}
        for c in CONDITIONS:
            ledger.check();lr=selection['selected'][c.key];execution=executions[c.key]
            weights=f'development/pilots/{c.key}/{pilot_key(lr)}/final.pt'
            args={'condition':c.key,'runtime':execution['runtime'],'checkpoint':weights}
            validation=run_job(root,f'selected-validation-{c.key}',{**args,'mode':'validate'},timeout=600 if execution['runtime']['compiled'] else None)
            audit_file=f'development/audits/{c.key}.json'
            audit=run_job(root,f'selected-audit-{c.key}',{**args,'mode':'audit','receipt':audit_file})
            performance=run_job(root,f'selected-performance-{c.key}',{**args,'mode':'profile','warmup':20,'steps':80,'repeats':3})
            overhead=run_job(root,f'selected-overhead-{c.key}',{**args,'mode':'overhead',
                'run_setup_seconds':max(0,performance['job_wall_seconds']-300*performance['mean_step_seconds'])})
            result['conditions'][c.key]={'lr':lr,'runtime':execution['runtime'],'checkpoint':weights,
                'checkpoint_sha256':read_json((root/weights).with_suffix('.sha256.json'))['sha256'],
                'performance':performance,'backend':validation['backend'],'inference_backends':validation['inference_backends'],
                'audit_file':audit_file,'audit_status':audit['numerical_status'],'audit_seconds':audit['seconds']+validation['seconds'],'overhead':overhead}
            atomic_json(root/'development/qualification-progress.json',result)
            if len(result['conditions'])<13:
                per=max(v['audit_seconds']+v['performance']['wall_seconds']+v['overhead']['inference_seconds']+
                        v['overhead']['dev_prefix_seconds']+v['overhead']['checkpoint_seconds'] for v in result['conditions'].values())
                ledger.affordability((13-len(result['conditions']))*per+1800)
        if identity(root)!=science:raise RuntimeError('Development identity changed')
        atomic_json(root/'development/result.json',result)
        q=quote(root,result)
        atomic_json(root/'status.json',{'status':q['formal_status'],'quote_sha256':q['sha256'],'at':utc()})
        return q
