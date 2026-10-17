"""CPU-only independent arithmetic from saved scalars, never reconstructed activations."""
from __future__ import annotations
import gzip, json, math, os, statistics
from pathlib import Path
from .plan import sha, write_new

def finite_scalars(value):
    if isinstance(value,float) and not math.isfinite(value):raise FloatingPointError('Nonfinite saved evidence')
    if isinstance(value,dict):
        for item in value.values():finite_scalars(item)
    elif isinstance(value,list):
        for item in value:finite_scalars(item)

def qualification_gates(rows: list[dict], limits: dict) -> dict:
    if [r['window'] for r in rows]!=list(range(8)):raise ValueError('Qualification window inventory')
    differences=[r['ce_bf16']-r['ce_fp32'] for r in rows]
    if any(not math.isfinite(x) for x in differences):raise FloatingPointError('Nonfinite reference CE')
    return {'no_op':all(r['noop_exact'] for r in rows),'repeat':all(r['repeat_exact'] for r in rows),
        'causal':all(r['causal_exact'] for r in rows),
        'logits':all(math.isfinite(r['relative_logits_l2']) and r['relative_logits_l2']<=limits['bf16_vs_fp32_relative_logits_max'] for r in rows),
        'ce_abs_mean':abs(statistics.mean(differences))<=limits['ce_abs_mean_max'],
        'ce_mean_abs':statistics.mean(map(abs,differences))<=limits['ce_mean_abs_max']}

def summarize_arm(rows: list[dict], windows: list[int]) -> dict:
    if [r['window'] for r in rows]!=windows:raise ValueError('Missing, duplicate or reordered window')
    invalid=[r['window'] for r in rows if r['status']=='undefined_rms']
    for r in rows:
        if r['status']=='undefined_rms':
            if r['zero_replacement_vectors']<=0:raise ValueError('Invalid undefined RMS count')
            continue
        if r['status']!='ok':raise ValueError('Unknown row status')
        if not all(math.isfinite(r[k]) for k in ('ce','baseline_ce','delta_ce','logits_difference_l2','baseline_logits_l2','logits_max_abs')):
            raise FloatingPointError('Nonfinite saved scoring scalar')
        if not math.isclose(r['delta_ce'],r['ce']-r['baseline_ce'],rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError('CE difference arithmetic failed')
    valid=[r for r in rows if r['status']=='ok']
    # A partial arm is never presented as a complete 256-window estimand.
    return {'windows':len(rows),'defined_windows':len(valid),'undefined_windows':invalid,
        'status':'undefined_rms' if invalid else 'complete',
        'ce_mean':None if invalid else statistics.mean(r['ce'] for r in valid),
        'delta_ce_mean':None if invalid else statistics.mean(r['delta_ce'] for r in valid)}

def review_qualification(plan_path: Path, directory: Path, output: Path) -> dict:
    p=json.loads(plan_path.read_text(encoding='utf-8'));receipts={};timings=[];checks=0
    for m in p['models']:
        path=directory/m['run']/'result.json';v=json.loads(path.read_text(encoding='utf-8'))
        if v['run']!=m['run'] or v['plan_sha256']!=sha(plan_path) or v['checkpoint_sha256']!=m['checkpoint']['sha256']:
            raise ValueError('Qualification identity changed')
        if v['status']!='passed' or v['state_unchanged'] is not True or v['rng_restored'] is not True:
            raise ValueError('Qualification or state preservation failed')
        gates=qualification_gates(v['windows'],p['qualification'])
        if not all(gates.values()) or gates!=v['gates']:raise ValueError('Forward qualification failed')
        if 'aten::_scaled_dot_product_flash_attention' not in v['prefill_operators']:
            raise ValueError('Frozen Flash full-sequence backend missing')
        if not set(v['adapter_probe_seconds'])=={a['name'] for a in m['arms']}:
            raise ValueError('Missing intervention timing probe')
        if set(v['adapter_probe_status'])!=set(v['adapter_probe_seconds']):raise ValueError('Missing intervention qualification probe')
        for probe in v['adapter_probe_status'].values():
            if probe['status']=='ok':
                if probe['repeat_exact'] is not True or probe['causal_exact'] is not True:raise ValueError('Intervention forward hard failure')
            elif probe['status']!='undefined_rms' or probe['zero_replacement_vectors']<=0:raise ValueError('Unknown probe status')
        if any(not math.isfinite(t) or t<=0 for t in v['adapter_probe_seconds'].values()):raise ValueError('Invalid timings')
        if v['memory']['allocated_bytes']>p['qualification']['allocated_gib_max']*2**30 or v['memory']['reserved_bytes']>p['qualification']['reserved_gib_max']*2**30:
            raise ValueError('Memory bound exceeded')
        timings.append(sum(v['adapter_probe_seconds'].values())*len(p['evaluation_windows']))
        receipts[f'{m["run"]}/result.json']=sha(path);checks+=len(v['windows'])*6+len(gates)+12
    result={'schema':'mechanism-v1-qualification-review','status':'passed','pid':os.getpid(),
        'plan_sha256':sha(plan_path),'files':receipts,'checks':checks,
        'projected_remaining_hours':sum(timings)*1.25/3600+1,
        'limits':'Saved CE/differences, exact flags, backend and timing receipts only; no activation replay.'}
    write_new(output,result);return result

def review_results(plan_path: Path, directory: Path, output: Path) -> dict:
    p=json.loads(plan_path.read_text(encoding='utf-8'));all_rows=[];files={};checks=0
    for m in p['models']:
        path=directory/m['run']/'windows.jsonl.gz';files[str(path.resolve())]=sha(path)
        groups={a['name']:[] for a in m['arms']}
        with gzip.open(path,'rt',encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)
                finite_scalars(r)
                if r['run']!=m['run'] or r['arm'] not in groups:raise ValueError('Unknown identity')
                if r['plan_sha256']!=sha(plan_path):raise ValueError('Changed plan')
                if r['checkpoint_sha256']!=m['checkpoint']['sha256']:raise ValueError('Changed checkpoint')
                if r['status']=='ok':
                    if [x['layer'] for x in r['geometry']]!=list(range(1,17)):raise ValueError('Layer coverage')
                    arm=next(a for a in m['arms'] if a['name']==r['arm'])
                    scopes={'early':(1,5),'middle':(6,10),'late':(11,16),'all':(1,16)}
                    lo,hi=scopes[arm['scope']]
                    if any(x['intervened']!=(arm['kind']!='none' and lo<=x['layer']<=hi) for x in r['geometry']):raise ValueError('Intervention layer coverage')
                    if arm['kind']=='none' and any(r[k]!=0 for k in ('delta_ce','logits_difference_l2','logits_max_abs')):raise ValueError('Baseline self difference nonzero')
                    for layer in r['geometry']:
                        for site,value in layer.items():
                            if isinstance(value,dict):
                                for pair in value['pairs']:
                                    if pair['defined']+pair['undefined']!=p['context']:raise ValueError('Pair counts')
                                    if (pair['cosine_mean'] is None)!=(pair['defined']==0):raise ValueError('Undefined cosine')
                                    if pair['cosine_mean'] is not None and not -1.000001<=pair['cosine_mean']<=1.000001:raise ValueError('Cosine range')
                                    checks+=1
                groups[r['arm']].append(r)
        for arm,rows in groups.items():
            summary=summarize_arm(rows,p['evaluation_windows']);checks+=len(rows)*3
            all_rows.append({'family':m['family'],'mode':m['mode'],'seed':m['seed'],'arm':arm,**summary})
    combined=[]
    for family,mode,arm in sorted({(r['family'],r['mode'],r['arm']) for r in all_rows}):
        subset=[r for r in all_rows if (r['family'],r['mode'],r['arm'])==(family,mode,arm)]
        values=[r['delta_ce_mean'] for r in subset]
        complete=all(v is not None for v in values)
        combined.append({'family':family,'mode':mode,'arm':arm,'seeds':[r['seed'] for r in subset],
            'seed_effects':values,'mean':statistics.mean(values) if complete else None,
            'sample_sd':statistics.stdev(values) if complete else None})
    result={'status':'passed','pid':os.getpid(),'checks':checks,'plan_sha256':sha(plan_path),'files':files,
        'rows':all_rows,'host_seed_summaries':combined,
        'limits':'Only saved scalar/count/CE arithmetic; geometry not reconstructed from unrecorded activations. No new significance tests.'}
    write_new(output,result);return result
