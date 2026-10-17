"""Fail-closed scientific identities, LR selection, quote and formal admission."""
from dataclasses import asdict
from pathlib import Path
import math
from .artifacts import atomic_json,read_json,file_hash,source_manifest,utc
from .config import (VERSION,CONDITIONS,BY_KEY,LEARNING_RATES,FORMAL_TOKENS,
                     TrainConfig,digest,protocol,formal_order)

def immutable(path,value):
    if path.exists():
        if read_json(path)!=value: raise RuntimeError(f'Immutable identity differs: {path}')
        return value
    atomic_json(path,value);return value

def checksum_record(value):
    if digest({k:v for k,v in value.items() if k!='sha256'})!=value.get('sha256'):
        raise RuntimeError('Immutable record checksum mismatch')
    return value

def identity(root):
    binding=read_json(root/'data/binding.json');holdout=read_json(root/'data/new-holdout/manifest.json')
    return {'version':VERSION,'source':source_manifest()['sha256'],'protocol':digest(protocol()),
            'train_dev':binding['sha256'],'holdout':holdout['sha256'],
            'exclusion_index':holdout['exclusion_index_sha256']}

def require_identity(root,expected):
    if identity(root)!=expected: raise RuntimeError('Source/protocol/data identity changed')

def pilot_key(lr): return f'lr-{lr:.0e}'

def select_learning_rates(results):
    """Select only among qualified common-family candidates; never rank structures."""
    families={}
    for c in CONDITIONS: families.setdefault(c.lr_family,[]).append(c.key)
    selected={};details={}
    for family,keys in families.items():
        candidates=[]
        for lr in LEARNING_RATES:
            rows=[results[(key,lr)] for key in keys]
            valid=all(r.get('status')=='complete' and r.get('nonfinite_events')==0 and
                      r.get('branch_opening_passed') is True and
                      math.isfinite(r['final_dev']['ce']) and math.isfinite(r['initial_dev']['ce']) and
                      r['initial_dev']['ce']-r['final_dev']['ce']>=.5 for r in rows)
            candidates.append({'lr':lr,'qualified':valid,'conditions':keys,
                               'mean_ce':sum(r['final_dev']['ce'] for r in rows)/len(rows) if valid else None})
        feasible=[c for c in candidates if c['qualified']]
        if not feasible: raise RuntimeError(f'No qualified learning rate for {family}')
        minimum=min(c['mean_ce'] for c in feasible)
        winner=min((c for c in feasible if c['mean_ce']<=minimum+1e-4),key=lambda c:c['lr'])
        details[family]={'candidates':candidates,'selected':winner['lr']}
        for key in keys: selected[key]=winner['lr']
    return {'selected':selected,'families':details,'criterion':'fixed dev prefix CE; 1e-4 ties prefer lower LR'}

def quote(root,development):
    """Raw train/periodic cost and conservative measured closing are disjoint."""
    from .budget import Ledger
    rows=[];closing=0.
    for c in CONDITIONS:
        item=development['conditions'][c.key];p=item['performance'];over=item['overhead']
        train=3*30517*p['budget_step_seconds']
        periodic=3*32*(over['dev_prefix_seconds']+over['checkpoint_seconds'])
        setup=3*over.get('run_setup_seconds',0)
        # Formal full7 for seed1001; measured full7 conservatively bounds each basic3 too.
        audit=3*item['audit_seconds'];evaluation=3*2*over['full_evaluation_seconds']
        inference=over['inference_seconds'];backup=3*over['backup_seconds']
        diagnostics=3*4*over.get('diagnostic_seconds',0)+over.get('gate_diagnostic_seconds',0)
        closing+=audit+evaluation+inference+backup
        rows.append({'condition':c.key,'label':c.label,'parameters':c.model_config().parameters(c.variant),
                     'train_seconds':train,'periodic_seconds':periodic,'setup_seconds':setup,
                     'diagnostic_seconds':diagnostics,'audit_seconds':audit,'evaluation_seconds':evaluation,
                     'inference_seconds':inference,'backup_seconds':backup,
                     'checkpoint_bytes':over['checkpoint_bytes'],'runtime':item['runtime'], 'lr':item['lr']})
    raw=sum(r['train_seconds']+r['periodic_seconds']+r['setup_seconds']+r['diagnostic_seconds'] for r in rows)
    reserve=max(4.,1.25*closing/3600)
    hours=1.25*raw/3600+reserve
    value={'version':VERSION,'at':utc(),'identity':identity(root),'development_sha256':digest(development),
           'runs':39,'tokens_each':FORMAL_TOKENS,'costs':rows,'safety_factor':1.25,
           'formal_raw_train_periodic_hours':raw/3600,'closing_raw_hours':closing/3600,
           'closing_reserve_hours':reserve,'requested_formal_hours':math.ceil(hours),
           'predicted_formal_hours':hours,'development_actual':Ledger(root).summary(),
           'total_development_plus_formal_hours':Ledger(root).summary()['used_hours']+hours,
           'formal_checkpoints_cloud_bytes':sum(9*r['checkpoint_bytes'] for r in rows),
           'formal_final_local_bytes':sum(3*r['checkpoint_bytes'] for r in rows),
           'formal_status':'awaiting_user_budget_approval','automatic_old_balance_reuse':False}
    if (root/'authorization-d3.json').exists():
        value.update(formal_status='awaiting_depth_diagnostics_cost_and_user_approval',
                     formal_quote_ceiling_hours=300,within_ceiling_before_depth=hours<=300,
                     depth_addon='not_run_pending_selected_models',quote_complete=False)
    value['sha256']=digest(value);immutable(root/'quote.json',value)
    atomic_json(root/'closing-estimate.json',{'raw_seconds':closing})
    return value

def approve_formal(root,hours,authorization):
    """Operator entry ONLY after the user accepts the measured quote and budget."""
    from .continuation import deny_unapproved_formal
    deny_unapproved_formal(root)
    q=checksum_record(read_json(root/'quote.json'));require_identity(root,q['identity'])
    if not authorization.strip() or not math.isfinite(hours) or hours<q['predicted_formal_hours']:
        raise ValueError('Explicit sufficient formal budget and user authorization required')
    value={'authorized':True,'hours':hours,'quote_sha256':q['sha256'],'identity':q['identity'],
           'user_authorization':authorization,'at':utc()}
    if (root/'formal-approval.json').exists(): raise FileExistsError('Formal authorization cannot be replaced')
    atomic_json(root/'formal-approval.json',value);return value

def freeze(root):
    from .continuation import deny_unapproved_formal
    deny_unapproved_formal(root)
    from .full_numerical import verify_audit_receipt
    a=read_json(root/'formal-approval.json');q=checksum_record(read_json(root/'quote.json'));dev=read_json(root/'development/result.json')
    require_identity(root,q['identity'])
    if not a.get('authorized') or a['quote_sha256']!=q['sha256'] or digest(dev)!=q['development_sha256']:
        raise PermissionError('Formal quote has not been approved with unchanged development evidence')
    if a['hours']<q['predicted_formal_hours']: raise RuntimeError('Approved formal budget insufficient')
    for c in CONDITIONS:
        item=dev['conditions'][c.key];audit=verify_audit_receipt(root/item['audit_file'])
        if (audit['identity']['checkpoint']!={'condition':c.key,'seed':19,'sha256':item['checkpoint_sha256']} or
            audit['identity']['model_config']!=asdict(c.model_config()) or audit['identity']['runtime']!=item['runtime']):
            raise RuntimeError('Selected development audit lineage mismatch')
    value={'version':VERSION,'identity':q['identity'],'approval_sha256':digest(a),'quote_sha256':q['sha256'],
           'conditions':dev['conditions'],'order':formal_order(),'formal_tokens':FORMAL_TOKENS,
           'warmup_steps':1526,'steps':30517,'evaluation':{'compiled':False,'micro_batch':1,'head_precision':'fp32'}}
    value['sha256']=digest(value);immutable(root/'freeze.json',value);return value

def require_frozen(root):
    from .continuation import deny_unapproved_formal
    deny_unapproved_formal(root)
    f=read_json(root/'freeze.json');require_identity(root,f['identity'])
    if digest({k:v for k,v in f.items() if k!='sha256'})!=f['sha256']:
        raise RuntimeError('Freeze checksum mismatch')
    a=read_json(root/'formal-approval.json')
    if not a.get('authorized') or digest(a)!=f['approval_sha256']: raise PermissionError('No valid formal authorization')
    if f['order']!=formal_order(): raise RuntimeError('Formal matrix changed')
    return f

def start_formal(root):
    f=require_frozen(root);a=read_json(root/'formal-approval.json');p=root/'formal-ledger.json'
    if p.exists():
        old=read_json(p)
        if old.get('freeze_sha256')!=f['sha256']: raise RuntimeError('Formal clock belongs to another freeze')
        return old
    value={'version':VERSION,'phase':'formal','allocation_hours':a['hours'],'approval_sha256':digest(a),
           'freeze_sha256':f['sha256'],'sessions':[{'start':utc(),'end':None,'evidence':'First authorized formal train phase'}]}
    from .budget import Ledger
    dev=Ledger(root).summary()
    if dev['used_hours']>36:raise RuntimeError('Development paid-time cap exceeded before formal handover')
    history=read_json(root/'development-ledger.json')
    if history['sessions'][-1]['end'] is None:
        history['sessions'][-1]['end']=value['sessions'][0]['start']
        history['sessions'][-1]['end_evidence']='Approved resource handover to the separately authorized formal budget'
        atomic_json(root/'development-ledger.json',history)
    atomic_json(p,value);return value

def formal_directory(root,row): return root/'formal'/f"{row['seed']}-{row['condition']}"

def admit_evaluation(root):
    from .full_numerical import verify_audit_receipt
    if (root/'evaluation-admission.json').exists():return require_evaluation_admission(root)
    f=require_frozen(root);files={}
    for row in formal_order():
        d=formal_directory(root,row);r=read_json(d/'result.json')
        if r['status']!='complete' or r['steps']!=30517 or r['tokens']!=FORMAL_TOKENS or r['nonfinite_events']:
            raise RuntimeError('All39 complete finite fixed-length runs are required')
        a=verify_audit_receipt(d/'audit.json')
        if (a['identity']['checkpoint']!={'sha256':r['final_sha256'],'seed':row['seed'],'condition':row['condition']} or
            a['identity']['model_config']!=asdict(BY_KEY[row['condition']].model_config()) or
            a['identity']['runtime']!=f['conditions'][row['condition']]['runtime']):
            raise RuntimeError('Final audit does not bind the actual final model')
        for name in ('result.json','audit.json','identity.json','final.sha256.json','backend.json'):
            files[(d/name).relative_to(root).as_posix()]=file_hash(d/name)
    value={'freeze_sha256':f['sha256'],'identity':f['identity'],'holdout_sha256':f['identity']['holdout'],
           'files':files,'hard_checks_passed':True,'runs':39,'at':utc()}
    value['sha256']=digest(value);immutable(root/'evaluation-admission.json',value);return value

def require_evaluation_admission(root):
    f=require_frozen(root);p=root/'evaluation-admission.json'
    if not p.exists(): raise PermissionError('New holdout scoring remains sealed until all39 final hard audits pass')
    a=read_json(p)
    if a['freeze_sha256']!=f['sha256'] or not a['hard_checks_passed'] or a['runs']!=39:
        raise PermissionError('Invalid evaluation admission')
    if digest({k:v for k,v in a.items() if k!='sha256'})!=a['sha256']: raise RuntimeError('Admission checksum changed')
    for name,sha in a['files'].items():
        p=root/name
        if root.resolve() not in p.resolve().parents or file_hash(p)!=sha: raise RuntimeError('Final evidence changed after admission')
    return a
