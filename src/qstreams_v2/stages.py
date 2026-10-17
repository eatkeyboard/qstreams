"""V2-only development and explicitly authorized formal stages."""
from dataclasses import asdict
from pathlib import Path
import math,shutil
from .artifacts import (atomic_json,read_json,archive_source,source_manifest,stage,Ledger,
                        require_disk,file_hash,utc)
from .audits import require_cpu,require_gpu
from .config import CONDITIONS,BY_KEY,LEARNING_RATES,PILOT_TOKENS,FORMAL_TOKENS,RuntimeConfig,digest,formal_order
from .data import verify_data,data_directory
from .holdout import verify_holdout
from .jobs import run_job,JobFailure
from .profiling import choose
from .workflow import (identity,immutable,select_learning_rates,pilot_key,quote,require_frozen,
                       start_formal,formal_directory,admit_evaluation)

def preflight(root):
    require_cpu(root);env=require_gpu()
    binding=read_json(root/'data/binding.json')
    if verify_data(data_directory(root/'data'))['sha256']!=binding['sha256']:raise RuntimeError('Historical train/dev changed')
    verify_holdout(root/'data/new-holdout',root/'data/excluded.sqlite')
    require_disk(root)
    return env

def _candidate(root,name,args):
    try:return run_job(root,name,args,timeout=600 if args['runtime']['compiled'] else None)
    except JobFailure as exc:
        allowed={'oom'}|({'compile_timeout','compiler','correctness'} if args['runtime']['compiled'] else set())
        if exc.receipt['kind'] not in allowed:raise
        row={'status':'excluded','runtime':args['runtime'],'condition':args['condition'],
             'reason':exc.receipt,'qualification':'not_run'}
        atomic_json(root/'development/excluded'/f'{name}.json',row);return row

def develop(root):
    root=Path(root);ledger=Ledger(root);ledger.check();env=preflight(root)
    with stage(root,'development'):
        science=identity(root);immutable(root/'development/identity.json',science)
        atomic_json(root/'development/environment.json',env)
        if not (root/'development/source.zip').exists():archive_source(root/'development/source.zip')
        executions={};smokes={}
        for c in CONDITIONS:
            ledger.check();base={'condition':c.key,'mode':'profile','warmup':0,'steps':1,'repeats':1}
            feasible=None
            for micro in (32,16,8,4,2,1):
                rt=asdict(RuntimeConfig(micro_batch=micro));args={**base,'runtime':rt}
                row=_candidate(root,f'probe-{c.key}-m{micro}',args)
                if row['status']=='complete':feasible=micro;break
            if feasible is None:raise RuntimeError(f'No feasible eager micro batch for {c.key}')
            smoke_dir=f'development/smoke/{c.key}'
            smoke=run_job(root,f'smoke-{c.key}',{'mode':'train','condition':c.key,
                  'runtime':asdict(RuntimeConfig(micro_batch=feasible)),'lr':3e-4,'tokens':128*32768,'run_directory':smoke_dir})
            if not smoke.get('branch_opening_passed'):raise RuntimeError(f'Execution/parameter opening failed: {c.key}')
            smokes[c.key]=smoke;weights=smoke_dir+'/final.pt';screens=[]
            for micro in sorted({feasible,max(1,feasible//2)},reverse=True):
                for compiled in (False,True):
                    rt=asdict(RuntimeConfig(micro_batch=micro,compiled=compiled))
                    screens.append(_candidate(root,f'screen-{c.key}-{int(compiled)}-m{micro}',
                          {'mode':'profile','condition':c.key,'runtime':rt,'checkpoint':weights,
                           'warmup':10,'steps':30,'repeats':1,'validate':True}))
            refinements=[]
            for compiled in (False,True):
                eligible=[r for r in screens if r['status']=='complete' and r['runtime']['compiled']==compiled]
                if not eligible:continue
                fastest=choose(eligible)
                refinements.append(_candidate(root,f'refine-{c.key}-{int(compiled)}',
                       {'mode':'profile','condition':c.key,'runtime':fastest['runtime'],'checkpoint':weights,
                        'warmup':20,'steps':80,'repeats':3,'validate':False}))
            executions[c.key]=choose(refinements)
            atomic_json(root/'development/execution-selection.json',executions)
            # Observable per-condition cost, with an explicit provisional audit/closing allowance.
            known=[r['budget_step_seconds'] for r in executions.values()]
            worst=max(known)
            remaining_pilots=sum(executions.get(k,{'budget_step_seconds':worst})['budget_step_seconds']*1525*3 for k in BY_KEY)
            pending_profiles=(13-len(executions))*max(60.,max(r['wall_seconds'] for r in refinements if r['status']=='complete')*2)
            ledger.affordability(remaining_pilots+pending_profiles+6*3600)
        pilot_results={};total_pilot=sum(executions[c.key]['budget_step_seconds']*1525*3 for c in CONDITIONS)
        consumed_pilot=0.
        for c in CONDITIONS:
            execution=executions[c.key]
            for lr in LEARNING_RATES:
                ledger.check();directory=f'development/pilots/{c.key}/{pilot_key(lr)}'
                args={'mode':'train','condition':c.key,'runtime':execution['runtime'],'lr':lr,'tokens':PILOT_TOKENS,
                      'run_directory':directory,'remaining_seconds':total_pilot-consumed_pilot+6*3600,
                      'step_seconds':execution['budget_step_seconds'],'expected_backend':execution['backend']}
                try:result=run_job(root,f'pilot-{c.key}-{pilot_key(lr)}',args)
                except JobFailure as exc:
                    if exc.receipt['kind']!='nonfinite':raise
                    result={'status':'unqualified','nonfinite_events':1,'evidence':exc.receipt}
                    atomic_json(root/directory/'unqualified.json',result)
                pilot_results[c.key,lr]=result
                consumed_pilot+=1525*execution['budget_step_seconds']
        selection=select_learning_rates(pilot_results)
        atomic_json(root/'development/learning-rate-selection.json',selection)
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
                per=max(v['audit_seconds']+v['performance']['wall_seconds']+sum(v['overhead']['inference_measurement']['rows'][i]['mean_seconds']*13 for i in range(4))
                        +v['overhead']['dev_prefix_seconds']+v['overhead']['checkpoint_seconds'] for v in result['conditions'].values())
                ledger.affordability((13-len(result['conditions']))*per+1800)
        if identity(root)!=science:raise RuntimeError('Development identity changed')
        atomic_json(root/'development/result.json',result)
        q=quote(root,result);atomic_json(root/'status.json',{'status':'awaiting_formal_budget_approval','quote_sha256':q['sha256'],'at':utc()})
        return q

def train_formal(root,*,resume=False):
    root=Path(root);f=require_frozen(root);preflight(root)
    expected=read_json(root/'quote.json')['formal_checkpoints_cloud_bytes']
    existing=sum(p.stat().st_size for p in (root/'formal').rglob('*.pt')) if (root/'formal').exists() else 0
    require_disk(root,max(0,expected-existing))
    with stage(root,'formal-train'):
        start_formal(root);ledger=Ledger(root,'formal');ledger.check('train')
        order=formal_order()
        for index,row in enumerate(order):
            c=BY_KEY[row['condition']];item=f['conditions'][c.key]
            remaining=0.
            for pending in order[index:]:
                v=f['conditions'][pending['condition']]
                remaining+=30517*v['performance']['budget_step_seconds']+32*(v['overhead']['dev_prefix_seconds']+v['overhead']['checkpoint_seconds'])+4*v['overhead']['diagnostic_seconds']
            ledger.affordability(remaining)
            d=formal_directory(root,row)
            args={'phase':'formal','mode':'train','condition':c.key,'runtime':item['runtime'],'lr':item['lr'],
                  'tokens':FORMAL_TOKENS,'seed':row['seed'],'run_directory':d.relative_to(root).as_posix(),
                  'remaining_seconds':remaining,'step_seconds':item['performance']['budget_step_seconds'],
                  'expected_backend':item['backend'],'resume':resume}
            run_job(root,f"formal-{row['seed']}-{c.key}",args)
        atomic_json(root/'formal-completion.json',{'status':'complete','runs':39,'freeze':f['sha256'],'at':utc()})
    return {'status':'complete','runs':39}

def evaluate_formal(root):
    root=Path(root);f=require_frozen(root)
    completion=read_json(root/'formal-completion.json')
    if completion.get('status')!='complete' or completion.get('runs')!=39 or completion.get('freeze')!=f['sha256']:
        raise RuntimeError('Complete fixed matrix required before final auditing/evaluation')
    for row in formal_order():
        value=read_json(formal_directory(root,row)/'result.json')
        if value['status']!='complete' or value['steps']!=30517 or value['tokens']!=FORMAL_TOKENS or value['nonfinite_events']:
            raise RuntimeError('Incomplete/nonfinite formal matrix')
    preflight(root)
    with stage(root,'formal-audit-evaluate'):
        ledger=Ledger(root,'formal')
        for row in formal_order():
            c=BY_KEY[row['condition']];item=f['conditions'][c.key];d=formal_directory(root,row)
            r=read_json(d/'result.json')
            if r['status']!='complete' or r['steps']!=30517:raise RuntimeError('Uniform final audit requires completed training')
            args={'phase':'formal','condition':c.key,'seed':row['seed'],'runtime':item['runtime'],
                  'checkpoint':(d/'final.pt').relative_to(root).as_posix()}
            v=run_job(root,f"final-validation-{row['seed']}-{c.key}",{**args,'mode':'validate'})
            from .operations import backend_comparable
            if backend_comparable(v['backend'])!=backend_comparable(item['backend']) or v['inference_backends']!=item['inference_backends']:
                raise RuntimeError('Frozen final training/cache/reference backend changed')
            run_job(root,f"final-audit-{row['seed']}-{c.key}",{**args,'mode':'audit','receipt':(d/'audit.json').relative_to(root).as_posix()})
        admit_evaluation(root)
        for row in formal_order():
            c=BY_KEY[row['condition']];item=f['conditions'][c.key];d=formal_directory(root,row)
            args={'phase':'formal','condition':c.key,'seed':row['seed'],'runtime':{**item['runtime'],'compiled':False,'micro_batch':1},
                  'checkpoint':(d/'final.pt').relative_to(root).as_posix()}
            for split in ('dev','holdout'):
                run_job(root,f"score-{row['seed']}-{c.key}-{split}",{**args,'mode':'evaluate','split':split,
                         'receipt':f"evaluation/{row['seed']}-{c.key}-{split}.json"})
            if row['seed']==1001:
                inference=run_job(root,f'inference-{c.key}',{**args,'mode':'inference'})
                atomic_json(root/'inference'/f'{c.key}.json',inference)
            if c.variant=='F_G_bal':
                run_job(root,f"gate-diagnostic-{row['seed']}",{**args,'mode':'gate-diagnostic','receipt':f"diagnostics/gates-{row['seed']}.json"})
        atomic_json(root/'evaluation-complete.json',{'status':'complete','runs':39,'freeze':f['sha256'],'at':utc()})
        return {'status':'complete','runs':39}
