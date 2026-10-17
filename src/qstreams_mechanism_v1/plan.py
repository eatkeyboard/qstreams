"""Exact checkpoint manifest and transparent provisional resource estimate."""
from __future__ import annotations
import hashlib,json,itertools,math
from pathlib import Path
from .interventions import Intervention,SCOPES

def sha(path: Path) -> str:return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(obj: object) -> str:return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write_new(path: Path,obj: object) -> None:
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=True,indent=2,allow_nan=False)

def source_files() -> dict:
    repo=Path(__file__).resolve().parents[2]
    paths=[p for name in ('qstreams_v2_32','qstreams_attn_transfer','qstreams_attn_transfer_run','qstreams_mechanism_v1') for p in (repo/'src'/name).glob('*.py')]
    paths += [repo/'protocol/qstreams-v2-32.json',repo/'protocol/qstreams-attn-transfer-r1.json']
    paths += [repo/'requirements/qstreams-v2-32-cloud-lock.txt',repo/'requirements/qstreams-v2-32-cpu-lock.txt']
    return {p.relative_to(repo).as_posix():sha(p) for p in sorted(paths)}

def arms(mode: str) -> list[Intervention]:
    return [Intervention()]+[Intervention('write' if mode=='qkv_o' else 'read',scope,rms) for scope in SCOPES for rms in (False,True)]

def generate(root: Path,paper: Path,out: Path) -> dict:
    if not (paper/'FREEZE.json').exists():raise RuntimeError('Paper must be frozen')
    backup=root/'closing-20261008/backup-manifest.json';data=root/'closing-162-20261012/report/combined-statistics.json'
    binding=root/'qualification-20261001/data-binding.json'
    accepted=root/'closing-20261008/ACCEPTANCE.json'
    if sha(accepted)!='627c4ff7189eeaaf5fa5a1b38a81773130b9efc210d171ade10a654cc842bc7d':raise RuntimeError('Acceptance changed')
    files=json.loads(backup.read_text(encoding='utf-8'))['files'];rows=json.loads(data.read_text(encoding='utf-8'))['rows']
    models=[]
    for family,mode,seed in itertools.product(('HC','MHC','GR'),('qkv','merged','qkv_o'),(1001,2002,3003)):
        run=f'{seed}-{family}-{mode}';ck=next(x for x in files if x['run']==run)
        score=next(x for x in rows if (x['family'],x['mode'],x['seed'])==(family,mode,seed))
        models.append({'run':run,'family':family,'mode':mode,'seed':seed,'checkpoint':ck,
            'dev_8M_seconds':score['dev_seconds'],'original_numeric_status':score['numeric_status'],
            'arms':[{'kind':a.kind,'scope':a.scope,'matched_rms':a.matched_rms,'name':a.name} for a in arms(mode)]})
    # Qualification: 8*(original/no-op/repeat/causal/FP32) + 9*3 arm
    # probes (timed/repeat/causal) + 1 profiled no-op = 68 forward calls.
    # Use actual final scores as baseline rates, not old training quote rates.
    raw=sum(m['dev_8M_seconds']*9*256/8192 for m in models)
    qraw=sum(m['dev_8M_seconds']*68/8192 for m in models)
    quote={'status':'provisional_bound_not_measured_new_engine','baseline_243_pass_equivalent_hours':raw/3600,
           'qualification_68_window_equivalent_hours':qraw/3600,
           'assumed_summary_and_intervention_slowdown':4,'assumed_fp32_qualification_slowdown':8,
           'safety_factor':1.25,'fixed_setup_io_review_hours':1,
           'estimated_total_hours':(4*raw+8*qraw)*1.25/3600+1,
           'proposed_cap_hours':math.ceil((4*raw+8*qraw)*1.25/3600+1),
           'qualification_subcap_hours':1,'per_model_timeout_seconds':1800,
           'storage_budget_gib':4,'new_model_backups':0,
           'rule':'Qualification must measure the new engine; if remaining wall-time projection exceeds cap, stop with evidence. No automatic extension.'}
    plan={'schema':'qstreams-mechanism-v1-plan','models':models,'model_count':27,'arms_per_model':9,'passes':243,
          'targets_per_pass':262144,'total_scoring_targets':63700992,'qualification_windows':list(range(8)),
          'evaluation_windows':list(range(16,272)),'context':1024,'batch':1,'optimizer_updates':0,
          'allowed_split':'dev','data_binding_sha256':sha(binding),'data_binding_path':str(binding),
          'paper_freeze_sha256':sha(paper/'FREEZE.json'),'source_files':source_files(),
          'inputs':{str(p):sha(p) for p in (backup,data,binding,accepted)},
          'qualification':{'no_op_logits':'bitwise_exact','repeat_logits':'bitwise_exact','causal_prefix':'bitwise_exact',
             'bf16_vs_fp32_relative_logits_max':.01,'ce_abs_mean_max':.0005,'ce_mean_abs_max':.0005,
             'allocated_gib_max':28,'reserved_gib_max':30,'no_inherited_admissions':True},
          'quote':quote,'GPU_authorized':False,'GPU_executed':False}
    out.mkdir(parents=True,exist_ok=True);write_new(out/'plan.json',plan)
    write_new(out/'authorization.example.json',{'approved':False,'human_statement':'','plan_sha256':sha(out/'plan.json'),
        'approval_evidence':'','cap_hours':quote['proposed_cap_hours'],'started_at_utc':None,'phases':['qualify','interventions'],
        'note':'Example only. Requires new human resource approval and one non-resetting cloud preflight clock; old 290h is not authorization.'})
    return plan
