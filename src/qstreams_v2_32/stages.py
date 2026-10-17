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
    from .development import develop as measured_development
    return measured_development(root)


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
